import json,numpy as np
from pathlib import Path
r=Path('runs/generator_loop_ablation42');rows=[]
for mode in ['baseline','shared_loop2','independent2']:
 p=r/mode;m=json.loads((p/'metrics.json').read_text());trajectory={}
 for split in ['val','test']:
  a=np.load(p/(split+'_samples.npz'));s=a['samples'].astype(float);y=a['truth'].astype(float);median=np.median(s,axis=1);vs=[]
  for i in range(6):
   for j in range(i+1,6):vs.append((abs(y[:,i]-y[:,j])**.5-(abs(s[:,:,i]-s[:,:,j])**.5).mean(1))**2)
  trajectory[split]={'variogram_p05':float(np.stack(vs).mean()),'median_increment_MAE':float(abs(np.diff(median,axis=1)-np.diff(y,axis=1)).mean()),'peak_value_MAE':float(abs(np.median(s.max(2),axis=1)-y.max(1)).mean()),'median_peak_hour_accuracy':float((median.argmax(1)==y.argmax(1)).mean()),'sample_mean_total_variation':float(abs(np.diff(s,axis=2)).sum(2).mean()),'truth_mean_total_variation':float(abs(np.diff(y,axis=1)).sum(1).mean())}
 rows.append({'mode':mode,**m,'trajectory':trajectory})
report={'protocol':json.loads((r/'protocol.json').read_text()),'runs':rows};(r/'summary.json').write_text(json.dumps(report,indent=2))
for row in rows:print(row['mode'],'params',row['parameters'],'steps',row['steps_run'],'best',row['best_step'],'valCRPS',row['scores']['val']['CRPS'],'test',json.dumps(row['scores']['test']),'trajectory',json.dumps(row['trajectory']['test']))
