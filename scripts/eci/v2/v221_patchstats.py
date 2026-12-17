import numpy as np, json, sys
RV='/nfs/scistore19/locatgrp/rcadei/artificial-causal-inference/results/vision/'
M=json.load(open(RV+'eci_v220/measure.json'))
S={}
for k,v in M['picks'].items():
    d,m,r,ro,b,c=k.split('|')
    if r=='p': S.setdefault((d,m),set()).update(x[0] for x in v)
SRC={('mice','v1'):(RV+'mice/eci/nes/matryoshka_btk_1024_k16_fg448al_s0/_cache/explorer/patch/n%04d.npz',512),
     ('mice','v2'):(RV+'eci_atlas_v220/res/v2f_mice_raw/v2tmp_PREDk16_s2901/_cache/explorer/patch/x%04d.npz',512),
     ('ants','v1'):(RV+'ants/eci/nes/matryoshka_btk_1024_k16_antsfg_s0/_cache/explorer/patch/n%04d.npz',512),
     ('ants','v2'):(RV+'eci_atlas_v220/res/v2f_ants_raw/v2tmp_PREDk16_s2903/_cache/explorer/patch/x%04d.npz',512)}
TILE={'mice':224,'ants':320}
import os
out={}
for (d,m),(pat,W) in SRC.items():
    rows=[]
    for j in sorted(S[(d,m)]):
        f=pat%j
        if not os.path.exists(f): continue
        z=np.load(f); vmax=float(z['vmax'])
        for L in ('frame','1s'):
            X=np.clip(z[f'all__{L}__top'].astype(np.float32),0,None)
            if L=='frame': X=X[:8]
            else: X=X[:40]
            G=X.shape[1]; cellpx=(TILE[d]/G)**2  # whole-frame tile
            act=(X>0).reshape(len(X),-1).sum(1)
            w=np.clip(X/vmax,0,1); alpha=0.65*w**0.7
            vis=(alpha>=0.25).reshape(len(X),-1).sum(1)*cellpx  # px^2 with alpha>=0.25 (w>=0.26)
            pk=X.reshape(len(X),-1).max(1)/vmax
            rows.append(dict(j=j,L=L,G=G,act_cells=float(np.median(act)),act_share=float(np.median(act)/G/G),
                             vis_px=float(np.median(vis)),peak_over_vmax=float(np.median(pk)),
                             mean_alpha_active=float(alpha[X>0].mean()) if (X>0).any() else 0))
    out[f'{d}_{m}']=rows
    for L in ('frame','1s'):
        r=[x for x in rows if x['L']==L]
        if not r: continue
        f=lambda k: np.median([x[k] for x in r])
        print(d,m,L,'n',len(r),'grid',r[0]['G'],'active cells/frame',f('act_cells'),'share %.4f'%f('act_share'),
              'visible px^2(alpha>=.25, whole-frame tile)',f('vis_px'),'peak/vmax %.2f'%f('peak_over_vmax'),'mean alpha on active %.3f'%f('mean_alpha_active'))
json.dump(out,open('/nfs/scistore19/locatgrp/rcadei/artificial-causal-inference/results/vision/eci_v221/patchstats.json','w'))
