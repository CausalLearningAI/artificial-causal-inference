import numpy as np, json, sys
REPO='/nfs/scistore19/locatgrp/rcadei/artificial-causal-inference'
sys.path.insert(0,REPO); sys.path.insert(0,REPO+'/scripts/eci')
import build_explorer as BE
B=REPO+'/results/vision/eci_atlas_v220/res/'
GEO={'mice':('v2f_mice_raw/v2tmp_PREDk16_s2901',224),'ants':('v2f_ants_raw/v2tmp_PREDk16_s2903',320)}
FS=json.load(open('/nfs/scistore19/locatgrp/rcadei/artificial-causal-inference/results/vision/eci_v221/framestats.json'))
out={}
for dom,(rel,tile) in GEO.items():
    js=sorted(set(FS[dom+'_v2']['NES_list'])|set(FS[dom+'_v2']['NESS_list']))
    for crop in (None,192,256,320,384):
        ins=tot=0; mass=[]; hot=[]
        for j in js:
            try: z=np.load(B+rel+f'/_cache/explorer/patch/x{j:04d}.npz')
            except FileNotFoundError: continue
            M=z['all__1s__top'].astype(np.float32)
            for k in range(min(len(M)//5,8)):
                m=np.clip(M[k*5:(k+1)*5],0,None); G=m.shape[1]; c=512/G
                org=BE.crop_origin(m,'fg448',512,512,crop) if crop else (0,0)
                cr=crop or 512
                for t in range(5):
                    mm=m[t]
                    if mm.max()<=0: continue
                    iy,ix=np.unravel_index(int(np.argmax(mm)),mm.shape)
                    cx,cy=(ix+.5)*c,(iy+.5)*c
                    tot+=1; ins+=(org[0]<=cx<=org[0]+cr) and (org[1]<=cy<=org[1]+cr)
                    yy,xx=np.mgrid[0:G,0:G]; X=(xx+.5)*c; Y=(yy+.5)*c
                    inn=(X>=org[0])&(X<=org[0]+cr)&(Y>=org[1])&(Y<=org[1]+cr)
                    mass.append(mm[inn].sum()/mm.sum())
                    hot.append(int((mm>=0.2*mm.max()).sum())*(c*tile/cr)**2)
        r=dict(frames=tot,max_inside=ins/tot,mass_inside_med=float(np.median(mass)),mass_inside_p10=float(np.quantile(mass,.1)),hot_px2_med=float(np.median(hot)),hard_lt100=float((np.array(hot)<100).mean()))
        out[f'{dom}_{crop}']=r; print(dom,crop,{a:round(b,3) for a,b in r.items()})
json.dump(out,open('/nfs/scistore19/locatgrp/rcadei/artificial-causal-inference/results/vision/eci_v221/crop1s.json','w'))
