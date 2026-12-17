import numpy as np, json, pandas as pd
RV='/nfs/scistore19/locatgrp/rcadei/artificial-causal-inference/results/vision/'
R=RV+'eci_atlas_v220/res/'
M=json.load(open(RV+'eci_v220/measure.json'))
DIRS={('mice','v1'):'online_mice/matryoshka_btk_1024_k16_fg448al_s0',('mice','v2'):'v2f_mice_raw/v2tmp_PREDk16_s2901',
      ('ants','v1'):'online_ants/matryoshka_btk_1024_k16_antsfg_s0',('ants','v2'):'v2f_ants_raw/v2tmp_PREDk16_s2903',
      ('frogs','v1'):'online_frogs/matryoshka_btk_1024_k16_frogsfg_s0',('frogs','v2'):'v2f_frogs_raw/v2tmp_PREDk16_s3001'}
out={}
for (d,m),rel in DIRS.items():
    nes=set()
    for k,v in M['picks'].items():
        dd,mm,r,ro,b,c=k.split('|')
        if dd==d and mm==m and r=='p' and int(b)<=256: nes|={x[0] for x in v}
    s=pd.read_csv(R+rel+'/dines/summary.csv')
    s=s[s.neuron.notna() & (s.prefix<=256)]
    if 'status' in s: s=s[~s.status.astype(str).str.contains('reject|fail|set', case=False, na=False)]
    ness={int(x) for x in s.neuron}
    z=np.load(R+rel+'/_cache/video_summaries_max.npz')
    rate,mean=z['full__rate'],z['full__mean']
    thr=np.load(R+rel+'/_cache/bout_thresholds_n2000000.npz')['thr'][1]
    W=rate.shape[1]; P=min(256,W)
    # reference: all first-256 neurons
    def st(js):
        js=sorted(js); r=rate[:,js]; mu=mean[:,js]
        tot=mu.sum(0); top5=np.sort(mu,0)[-5:].sum(0)/np.maximum(tot,1e-12)
        return dict(n=len(js), fire_frames_med=float(np.median(r.mean(0))), vids_any_med=float(np.median((r>0).mean(0))),
                    vids_ge1pct_med=float(np.median((r>=0.01).mean(0))),
                    code_when_active_med=float(np.median(mu.sum(0)/np.maximum(r.sum(0),1e-12))),
                    mean_code_med=float(np.median(mu.mean(0))), top5vid_share_med=float(np.median(top5)), uniform5=5/rate.shape[0],
                    q95_zero=int((thr[js]==0).sum()))
    out[f'{d}_{m}']={'NES':st(nes),'NESS':st(ness) if ness else None,'all_first256':st(range(P)),'nvid':int(rate.shape[0]),
                     'NES_list':sorted(nes),'NESS_list':sorted(ness)}
    for k in ('NES','NESS','all_first256'):
        v=out[f'{d}_{m}'][k]
        if v: print(d,m,k,{a:(round(b,4) if isinstance(b,float) else b) for a,b in v.items()})
json.dump(out,open('/nfs/scistore19/locatgrp/rcadei/artificial-causal-inference/results/vision/eci_v221/framestats.json','w'),indent=1)
