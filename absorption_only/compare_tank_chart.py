"""Compare fixed and generated absorption against the TankImage-I clear LED sequence."""
import csv
import json
from pathlib import Path
import mitsuba as mi
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'outputs' / 'tank_chart'
OUT.mkdir(exist_ok=True)
SRC = ROOT.parent / 'data' / 'TankImage-I'
mi.set_variant('scalar_rgb')
DIST = list(range(50, 121, 10))
# Outer corners of the 6x4 patch grid, clockwise from top left, in inspection sheet tile coordinates.
CORNERS = [
 [(89,54),(374,49),(380,200),(85,194)],
 [(145,79),(356,76),(358,184),(143,181)],
 [(175,91),(348,88),(350,176),(174,175)],
 [(197,97),(348,96),(349,172),(196,171)],
 [(210,105),(338,104),(339,168),(209,168)],
 [(209,110),(322,109),(323,166),(209,166)],
 [(217,114),(319,113),(319,163),(216,163)],
 [(215,115),(309,115),(309,163),(215,162)]]
# Conventional approximate ColorChecker Classic sRGB values; mounted upside down in photos.
palette = np.array([[115,82,68],[194,150,130],[98,122,157],[87,108,67],[133,128,177],[103,189,170],
 [214,126,44],[80,91,166],[193,90,99],[94,60,108],[157,188,64],[224,163,46],
 [56,61,150],[70,148,73],[175,54,60],[231,199,31],[187,86,149],[8,133,161],
 [243,243,242],[200,200,200],[160,160,160],[122,122,121],[85,85,85],[52,52,52]])[::-1]
def linear(x):
    return np.where(x <= .04045, x/12.92, ((x+.055)/1.055)**2.4)
def srgb(x):
    x = np.maximum(x,0)
    return np.clip(np.where(x<=.0031308,12.92*x,1.055*x**(1/2.4)-.055),0,1)*255
def photo(i):
    im = Image.open(SRC / f'ColorChart_325_{DIST[i]}_led.bmp').convert('RGB')
    q = np.array(CORNERS[i]) * [2,576/270]
    return im.transform((180,120),Image.Transform.QUAD,tuple(q[[0,3,2,1]].flatten()),Image.Resampling.BILINEAR)
def centers(array, statistic=np.median):
    h,w = array.shape[:2]
    return np.array([statistic(array[round((r+.30)*h/4):round((r+.70)*h/4),round((c+.30)*w/6):round((c+.70)*w/6)],axis=(0,1)) for r in range(4) for c in range(6)])
def render(cm, a):
    z=cm/100
    s=np.array([.153,.173,.183])
    rgb=lambda x:dict(type='rgb',value=list(x))
    T=mi.ScalarTransform4f()
    scene={'type':'scene','integrator':{'type':'volpath','max_depth':8},
       'water':{'type':'homogeneous','sigma_t':rgb(s+a),'albedo':rgb(s/(s+a)),'phase':{'type':'hg','g':.9}},
       'camera':{'type':'perspective','fov':float(np.degrees(2*np.arctan(.2794/2/z))),'fov_axis':'x',
         'to_world':T.look_at(origin=[0,0,0],target=[0,0,-1],up=[0,1,0]),'medium':{'type':'ref','id':'water'},
         'film':{'type':'hdrfilm','width':96,'height':64,'rfilter':{'type':'box'}}},
       'lamp':{'type':'rectangle','to_world':T.look_at(origin=[-.5,0,0],target=[0,0,-.85],up=[0,1,0]) @ T.scale([.06,.06,1]),
               'emitter':{'type':'area','radiance':80}},
       'board':{'type':'rectangle','to_world':T.translate([0,0,-z-.0001]) @ T.scale([.1397,.10795,1]),
                'bsdf':{'type':'diffuse','reflectance':.012}}}
    # Rectified grid uses square sampling cells. Physical chart backing extends beyond the patches.
    cell=.2794/6
    for j,col in enumerate(linear(palette/255)):
        r,c=divmod(j,6)
        scene[f'p{j}']={'type':'rectangle','to_world':T.translate([(c-2.5)*cell,(1.5-r)*cell,-z]) @ T.scale([cell*.46,cell*.46,1]),
           'bsdf':{'type':'diffuse','reflectance':rgb(col)}}
    return np.asarray(mi.render(mi.load_dict(scene),spp=256,seed=176)).copy()
def write(name,rows):
    with (OUT/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def font(n):
    return ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf',n)
def main():
    photos=[photo(i) for i in range(8)]
    real=np.array([centers(np.asarray(p)) for p in photos])
    # Shared exposure/white balance from the 50 cm dark and middle grey patches.
    calib=centers(render(50,np.zeros(3)))
    gain=np.median(linear(real[0,1:3]/255)/calib[1:3],axis=0)
    with (ROOT/'outputs/absorption_generated_spectra.csv').open() as f: samples=list(csv.DictReader(f))
    panels=[photos]; scores=[]; details=[]; optics=[]
    for typ,fixed in [('II',[.334,.0622,.0241]),('III',[.336,.0646,.0388])]:
        spectra=[('fixed',fixed)]
        for row in samples:
            if row['type']==typ:
                bands=sorted((int(k[1:]),float(v)) for k,v in row.items() if k.startswith('a'))
                spectra.append((row['draw'],np.interp([650,550,450],*zip(*bands))))
        images=[]
        for draw,a in spectra:
            optics.append(dict(type=typ,draw=draw,a650=a[0],a550=a[1],a450=a[2]))
            images.append(np.array([srgb(render(d,np.array(a))*gain) for d in DIST]))
        stack=np.array(images)
        patch=np.array([[centers(im) for im in group] for group in stack])
        for label,ims,pred in [('fixed',stack[0],patch[0]),('CVAE median',np.median(stack[1:],axis=0),np.median(patch[1:],axis=0))]:
            panels.append([Image.fromarray(np.uint8(np.rint(im))) for im in ims])
            for i,d in enumerate(DIST):
                delta=(pred[i]-pred[0])-(real[i]-real[0])
                err=np.abs(delta)
                usable=(real[i]<250)&(real[0]<250)
                ds=np.abs((patch[1:,i]-patch[1:,0])-(real[i]-real[0])).mean(axis=(1,2))
                scores.append(dict(type=typ,model=label,cm=d,change_MAE=err.mean(),absolute_MAE=np.abs(pred[i]-real[i]).mean(),
                   unsaturated_change_MAE=err[usable].mean(),valid_channels=int(usable.sum()),
                   draw_min=ds.min() if label.startswith('CVAE') else '',draw_max=ds.max() if label.startswith('CVAE') else ''))
                for j in range(24):
                    rec=dict(type=typ,model=label,cm=d,classic_patch=24-j)
                    for k,ch in enumerate('RGB'):
                        rec.update({f'real_{ch}':real[i,j,k],f'render_{ch}':pred[i,j,k],f'change_error_{ch}':delta[j,k]})
                    details.append(rec)
    write('errors.csv',scores);write('patch_measurements.csv',details);write('absorption_used.csv',optics)
    (OUT/'calibration.json').write_text(json.dumps({'linear_rgb_gains':gain.tolist(),'calibration_cm':50,'clip_threshold':250,'spp':256},indent=2))
    canvas=Image.new('RGB',(980,8*114+55),'white'); dr=ImageDraw.Draw(canvas)
    for k,name in enumerate(['Tank photo','II fixed','II CVAE median','III fixed','III CVAE median']):
        dr.text((55+184*k,10),name,font=font(17),fill='black')
        for i,p in enumerate(panels[k]):
            y=42+114*i
            canvas.paste(p.resize((158,105)),(55+184*k,y))
            if k==0:dr.text((3,y+40),f'{DIST[i]} cm',font=font(13),fill='black')
    canvas.save(OUT/'photos_and_renders.png')
if __name__=='__main__':main()
