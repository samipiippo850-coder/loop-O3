import json,numpy as np
from pathlib import Path
from train_ozone import metrics
rows=[]
def q95(x):
 a=np.sort(x.ravel());return float(max(0,a[min(len(a)-1,int(np.ceil((len(a)+1)*.95))-1)]))
for seed in [42,43,44,45]:
 for arm in ['baseline','single_residual','shared_loop2','independent2']:
  data={}
  for split in ['val','test']:
   p=(Path('runs/generator_single_residual')/f'seed{seed}') if arm=='single_residual' else Path(f'runs/generator_loop_ablation{seed}')/arm
   a=np.load(p/(split+'_samples.npz'));s=a['samples'].astype(float);c=np.median(s,axis=1);y=a['truth'].astype(float);s=np.concatenate([s,c[:,None]],axis=1);data[split]=(c,y,s-c[:,None])
  n=len(data['val'][0])//2;c,y,r=(v[:n] for v in data['val']);lo,hi=np.quantile(r,[.05,.95],axis=1);l=q95((c-y)/np.maximum(-lo,.1));u=q95((y-c)/np.maximum(hi,.1));scores={}
  for split in ['val','test']:
   c,y,r=data[split]
   if split=='val':c,y,r=(v[n:] for v in [c,y,r])
   s=(c[:,None]+np.where(r<0,l*r,u*r)).clip(0);assert np.allclose(np.median(s,axis=1),c);scores[split]=metrics(s,y)
  rows.append({'seed':seed,'arm':arm,'scores':scores})
agg={arm:{split:{k:float(np.mean([r['scores'][split][k] for r in rows if r['arm']==arm])) for k in ['MAE','CRPS','coverage90','width90']} for split in ['val','test']} for arm in ['baseline','single_residual','shared_loop2','independent2']}
Path('runs/generator_attribution/calibration_without_center.json').write_text(json.dumps({'rows':rows,'aggregate':agg},indent=2));print(json.dumps(agg))
