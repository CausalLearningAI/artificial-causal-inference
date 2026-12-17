import numpy as np, json, sys
from PIL import Image
REPO='/nfs/scistore19/locatgrp/rcadei/artificial-causal-inference'
sys.path.insert(0,REPO); sys.path.insert(0,REPO+'/scripts/eci')
from pathlib import Path
import src.eci.viz as VZ
from src.eci.foreground import rotate_image
import matplotlib; matplotlib.use('Agg'); cmap=matplotlib.colormaps['turbo']
rot=VZ.frame_rot90('matryoshka_btk_1024_k16_fg448al_s0', Path(REPO)/'dataset')
RV=REPO+'/results/vision/'
FS=json.load(open('/nfs/scistore19/locatgrp/rcadei/artificial-causal-inference/results/vision/eci_v221/framestats.json'))
cfg={'v1':(RV+'mice/eci/nes/matryoshka_btk_1024_k16_fg448al_s0/_cache/explorer/','n'),
     'v2':(RV+'eci_atlas_v220/res/v2f_mice_raw/v2tmp_PREDk16_s2901/_cache/explorer/','x')}
out={}
for m,(W,p) in cfg.items():
    P=json.load(open(W+'picks.json')); picks=P['by_key']['max']; fp=P['frame_path']
    lum=[]; dT=[]; dA=[]
    for j in FS['mice_'+m]['NES_list'][:20]:
        if str(j) not in picks or not Path(W+f'patch/{p}{j:04d}.npz').exists(): continue
        z=np.load(W+f'patch/{p}{j:04d}.npz'); vmax=float(z['vmax'])
        X=z['all__frame__top'][:4].astype(np.float32)
        rows=[c['rows'][0] for c in picks[str(j)]['clips']['all']['frame']['top'][:4]]
        for x,r in zip(X,rows):
            im=Image.open(REPO+'/dataset/'+fp[str(r)]).convert('RGB'); im=np.asarray(rotate_image(im,int(rot[int(r)])))
            box=(0.,0.,float(im.shape[1]))
            t=VZ._overlay_rgb(im,x,box,vmax,cmap,style='patch',mark=False).astype(float)
            a=VZ._overlay_rgb(im,x,box,vmax,cmap,style='alpha',mark=False).astype(float)
            G=x.shape[0]; H=np.array(Image.fromarray(x).resize((im.shape[1],)*2,Image.NEAREST))>0
            if not H.any(): continue
            g=im.astype(float).mean(2)
            lum.append(g[H].mean()); dT.append(np.abs(t-im).sum(2)[H].mean()); dA.append(np.abs(a-im).sum(2)[H].mean())
    out[m]=dict(n=len(lum),under_luminance_med=float(np.median(lum)),turbo_change_med=float(np.median(dT)),alpha_change_med=float(np.median(dA)))
    print(m,out[m])
json.dump(out,open('/nfs/scistore19/locatgrp/rcadei/artificial-causal-inference/results/vision/eci_v221/contrast.json','w'))
