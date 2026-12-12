import json,numpy as np
from pathlib import Path
r={}
for split in ['train','val','test']:
 a=np.load('runs/tft_width56_shared/width56/'+split+'_teacher_targets.npz');c=a['teacher_quantiles'][:,:,0];res=a['truth']-c
 v={'true_residual_std':float(res.std()),'quantiles':np.quantile(res,[.05,.5,.95]).tolist(),'MAE':float(abs(res).mean())}
 p=Path('runs/loop_tft_drifting_v1/42_drift_only')/(split+'_samples.npz')
 if p.exists():
  s=np.load(p)['samples'];g=s-c[:,None];v['generated_residual_std']=float(g.std());v['mean_conditional_std']=float(g.std(1).mean());v['generated_quantiles']=np.quantile(g,[.05,.5,.95]).tolist()
 r[split]=v
Path('runs/loop_generation_scale_audit.json').write_text(json.dumps(r,indent=2));print(json.dumps(r))
