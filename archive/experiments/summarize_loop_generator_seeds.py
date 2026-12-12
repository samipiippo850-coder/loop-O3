import json,numpy as np
from pathlib import Path
rows=[]
for seed in [42,43,44,45]:
 for mode in ['shared_loop2','independent2']:
  p=Path(f'runs/generator_loop_ablation{seed}')/mode;m=json.loads((p/'metrics.json').read_text());traj={}
  for split in ['val','test']:
   a=np.load(p/(split+'_samples.npz'));s=a['samples'].astype(float);y=a['truth'].astype(float);med=np.median(s,axis=1);vs=[]
   for i in range(6):
    for j in range(i+1,6):vs.append((abs(y[:,i]-y[:,j])**.5-(abs(s[:,:,i]-s[:,:,j])**.5).mean(1))**2)
   traj[split]={'variogram':float(np.stack(vs).mean()),'peak_MAE':float(abs(np.median(s.max(2),axis=1)-y.max(1)).mean()),'increment_MAE':float(abs(np.diff(med,axis=1)-np.diff(y,axis=1)).mean())}
  rows.append({'seed':seed,'mode':mode,'metrics':m,'trajectory':traj})
agg={}
for mode in ['shared_loop2','independent2']:
 selected=[r for r in rows if r['mode']==mode];agg[mode]={}
 for split in ['val','test']:
  vals={k:[r['metrics']['scores'][split][k] for r in selected] for k in ['MAE','CRPS','coverage90','width90','energy_score']}
  vals.update({k:[r['trajectory'][split][k] for r in selected] for k in ['variogram','peak_MAE','increment_MAE']});agg[mode][split]={k:{'mean':float(np.mean(v)),'std':float(np.std(v,ddof=1))} for k,v in vals.items()}
pairs=[]
for seed in [42,43,44,45]:
 a=next(r for r in rows if r['seed']==seed and r['mode']=='shared_loop2');b=next(r for r in rows if r['seed']==seed and r['mode']=='independent2');pairs.append({'seed':seed,'val_CRPS_shared_minus_independent':a['metrics']['scores']['val']['CRPS']-b['metrics']['scores']['val']['CRPS'],'test_CRPS_shared_minus_independent':a['metrics']['scores']['test']['CRPS']-b['metrics']['scores']['test']['CRPS'],'steps_shared':a['metrics']['steps_run'],'steps_independent':b['metrics']['steps_run']})
r=Path('runs/generator_loop_multiseed');(r/'summary.json').write_text(json.dumps({'runs':rows,'aggregate':agg,'pairs':pairs},indent=2));print(json.dumps({'aggregate':agg,'pairs':pairs}))
