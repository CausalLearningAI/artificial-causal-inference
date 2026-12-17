import numpy as np, json
RV='/nfs/scistore19/locatgrp/rcadei/artificial-causal-inference/results/vision/'
FS=json.load(open('/nfs/scistore19/locatgrp/rcadei/artificial-causal-inference/results/vision/eci_v221/framestats.json'))
cfg={'v1':(RV+'mice/eci/nes/matryoshka_btk_1024_k16_fg448al_s0/_cache/explorer/','n','/nfs/scistore19/locatgrp/rcadei/artificial-causal-inference/dataset/mice/v1/eci/codes/matryoshka_btk_1024_k16_fg448al_s0/n_fg.npy'),
     'v2':(RV+'eci_atlas_v220/res/v2f_mice_raw/v2tmp_PREDk16_s2901/_cache/explorer/','x','/mnt/beegfs/locatgrp/shared/rcadei/eci_codes/v2_nes/mice/nes_codes/v2tmp_PREDk16_s2901/n_fg.npy')}
res={}
for m,(W,p,nf) in cfg.items():
    picks=json.load(open(W+'picks.json'))['by_key']['max']
    nfg=np.load(nf,mmap_mode='r')
    A,F,N,H=[],[],[],[]
    for j in FS['mice_'+m]['NES_list']:
        if str(j) not in picks: continue
        try: z=np.load(W+f'patch/{p}{j:04d}.npz')
        except FileNotFoundError: continue
        X=z['all__frame__top'][:8].astype(np.float32); rows=[c['rows'][0] for c in picks[str(j)]['clips']['all']['frame']['top'][:8]]
        for x,r in zip(X,rows):
            a=(x>0).sum(); n=int(nfg[r]); A.append(a); N.append(n); F.append(a/max(n,1)); H.append((x>=0.2*x.max()).sum())
    res[m]=dict(n_maps=len(A),active_tokens_med=float(np.median(A)),fg_tokens_med=float(np.median(N)),share_of_animal_med=float(np.median(F)),
                hot_cells_med=float(np.median(H)),grid=X.shape[1])
    print(m,res[m])
json.dump(res,open('/nfs/scistore19/locatgrp/rcadei/artificial-causal-inference/results/vision/eci_v221/animalshare.json','w'))
