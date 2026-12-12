import json,numpy as np,pandas as pd
from pathlib import Path
from train_ozone import metrics
base=json.loads(Path('runs/paired_diffusion_multiseed/pred_level_review.json').read_text());rows=[];lambdas=[0.,.1,.25,.5,.75,1.]
for run in base['runs']:
 seed=run['seed'];edges=run['prediction_bin_edges'];glob=run['global'];bins=run['season_factors'];row={'seed':seed,'evaluation':{}}
 for split in ['val','test']:
  a=np.load('runs/tft_width56_shared/width56/'+split+'_teacher_targets.npz');b=np.load(f'runs/loop_diffusion_paired{seed}/'+split+'_samples.npz');c=a['teacher_quantiles'][:,:,0].astype(float);y=a['truth'].astype(float);assert np.array_equal(b['truth'],y);s=b['samples'].astype(float);r=s-np.median(s,axis=1)[:,None];r=np.concatenate([r,np.zeros_like(c[:,None])],axis=1);g=np.digitize(c,edges);eligible=np.ones(y.shape,dtype=bool)
  if split=='val':eligible[:len(y)//2]=False
  masks={'all':eligible,'high90':eligible&(y>=base['thresholds']['0.9']),'high95':eligible&(y>=base['thresholds']['0.95'])};row['evaluation'][split]={}
  for strength in lambdas:
   lower=np.full(c.shape,glob[0]);upper=np.full(c.shape,glob[1])
   for j in range(4):
    lower[g==j]=(1-strength)*glob[0]+strength*bins[str(j)][0];upper[g==j]=(1-strength)*glob[1]+strength*bins[str(j)][1]
   samples=(c[:,None]+np.where(r<0,r*lower[:,None],r*upper[:,None])).clip(0);assert np.allclose(np.median(samples,axis=1),c);flat=samples.transpose(0,2,1).reshape(-1,129,1);yf=y.reshape(-1,1);row['evaluation'][split][str(strength)]={}
   for group,mask in masks.items():
    mask=mask.ravel();z=flat[mask];yy=yf[mask];m=metrics(z,yy);lo,hi=np.quantile(z,[.05,.95],axis=1);m['interval_score90']=float((hi-lo+20*np.maximum(lo-yy,0)+20*np.maximum(yy-hi,0)).mean());m['count']=int(mask.sum());row['evaluation'][split][str(strength)][group]=m
 rows.append(row)
agg={}
for split in ['val','test']:
 agg[split]={}
 for strength in lambdas:
  key=str(strength);agg[split][key]={group:{k:float(np.mean([r['evaluation'][split][key][group][k] for r in rows])) for k in ['MAE','CRPS','coverage90','width90','interval_score90']} for group in ['all','high90','high95']}
globalval=agg['val']['0.0']['all'];eligible=[key for key,v in agg['val'].items() if v['all']['CRPS']<=globalval['CRPS']*1.01 and v['all']['coverage90']>=globalval['coverage90']-.005]
selected=min(eligible,key=lambda key:agg['val'][key]['high90']['interval_score90'])
report={'protocol':'linear shrink: (1-lambda)*global+lambda*bin; calibration fits unchanged; select shared lambda across3 seeds using validation latter-half high90 interval score, requiring all CRPS<=global*1.01 and all coverage>=global-.005; test not selection; historical exploratory','selected_lambda':selected,'runs':rows,'aggregate':agg}
Path('runs/paired_diffusion_multiseed/shrinkage_review.json').write_text(json.dumps(report,indent=2));print('SELECTED',selected)
for split,vals in agg.items():
 for strength,v in vals.items():print(split,strength,'allCRPS',round(v['all']['CRPS'],4),'high90_cov',round(v['high90']['coverage90']*100,2),'high90_IS',round(v['high90']['interval_score90'],2),'high95_cov',round(v['high95']['coverage90']*100,2),'allMAE',v['all']['MAE'])
