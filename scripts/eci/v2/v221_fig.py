import numpy as np, json, sys
from PIL import Image, ImageDraw
from pathlib import Path
REPO='/nfs/scistore19/locatgrp/rcadei/artificial-causal-inference'
sys.path.insert(0,REPO); sys.path.insert(0,REPO+'/scripts/eci')
import src.eci.viz as VZ, build_explorer as BE
from src.eci.foreground import rotate_image
from scipy import ndimage
import matplotlib; matplotlib.use('Agg'); cmap=matplotlib.colormaps['turbo']
rot=VZ.frame_rot90('matryoshka_btk_1024_k16_fg448al_s0', Path(REPO)/'dataset')
RV=REPO+'/results/vision/'
def load(m,j):
    W,p={'v1':(RV+'mice/eci/nes/matryoshka_btk_1024_k16_fg448al_s0/_cache/explorer/','n'),'v2':(RV+'eci_atlas_v220/res/v2f_mice_raw/v2tmp_PREDk16_s2901/_cache/explorer/','x')}[m]
    P=json.load(open(W+'picks.json')); z=np.load(W+f'patch/{p}{j:04d}.npz')
    return P, z
def contour(im, m, c):
    # outline of active cells (code>0) in white
    G=m.shape[0]; H=np.array(Image.fromarray((m>0).astype(np.uint8)*255).resize((im.shape[1],)*2,Image.NEAREST))>0
    e=H & ~ndimage.binary_erosion(H,iterations=2)
    out=im.copy(); out[e]=(255,255,255); return out
def tiles(m,j,k):
    P,z=load(m,j); fp=P['frame_path']; c=P['by_key']['max'][str(j)]['clips']['all']['frame']['top'][k]; r=c['rows'][0]
    x=z['all__frame__top'][k].astype(np.float32); vmax=float(z['vmax'])
    im=np.asarray(rotate_image(Image.open(REPO+'/dataset/'+fp[str(r)]).convert('RGB'),int(rot[int(r)])))
    box=(0.,0.,512.)
    t=VZ._overlay_rgb(im,x,box,vmax,cmap,style='patch')
    out=[Image.fromarray(t).resize((224,224),Image.LANCZOS)]
    if m=='v2':
        o=BE.crop_origin(x[None],'fg448',512,512,192); out.append(Image.fromarray(t).crop((o[0],o[1],o[0]+192,o[1]+192)).resize((224,224),Image.LANCZOS))
        o=BE.crop_origin(x[None],'fg448',512,512,320); tc=contour(t,x,None)
        out.append(Image.fromarray(tc).crop((o[0],o[1],o[0]+320,o[1]+320)).resize((224,224),Image.LANCZOS))
    return out
rowsv1=[tiles('v1',49,k)[0] for k in range(2)]+[tiles('v1',123,0)[0]]
v2a=tiles('v2',67,0); v2b=tiles('v2',91,0)
canvas=Image.new('RGB',(224*4+30,224*2+60),'white'); d=ImageDraw.Draw(canvas)
for i,t in enumerate(rowsv1): canvas.paste(t,(i*234,20))
d.text((2,2),'v1 top frames as on the page (whole frame, 224 px): #49, #49, #123',fill='black')
for i,t in enumerate([v2a[0],v2a[1],v2a[2],v2b[0]]): canvas.paste(t,(i*234,264))
d.text((2,246),'v2 #67: whole frame (page 1 s) | crop 192 (page frame) | proposed crop 320 + outline | v2 #91 whole frame',fill='black')
canvas.save(REPO+'/results/vision/eci_v221/fig_tiles_v1_v2.png',optimize=True)
print('ok')
