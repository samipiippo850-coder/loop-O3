import json,numpy as np
from pathlib import Path
from train_ozone import metrics
report={}
for name in ['loop_diffusion_paired42','loop_diffusion_paired43','loop_diffusion_paired44']:
 data={}
 for split in ['val','test']:
  a=np.load('runs/tft_width56_shared/width56/'+split+'_teacher_targets.npz');b=np.load('runs/'+name+'/'+split+'_samples.npz');assert np.array_equal(a['truth'],b['truth'])
  c=a['teacher_quantiles'][:,:,0].astype(float);y=a['truth'].astype(float);samples=b['samples'].astype(float);r=samples-np.median(samples,axis=1)[:,None];data[split]=(c,y,r)
 n=len(data['val'][0])//2;c,y,r=(v[:n] for v in data['val']);lo,hi=np.quantile(r,[.05,.95],axis=1)
 score=np.maximum((c-y)/np.maximum(-lo,.1),(y-c)/np.maximum(hi,.1));flat=score.ravel();rank=min(len(flat)-1,int(np.ceil((len(flat)+1)*.9))-1);factor=float(max(0,np.sort(flat)[rank]))
 out={'factor':factor,'calibration_windows':n,'evaluation':{},'point_output':'unchanged TFT; generated sample median reported separately','limitations':'historical model selection used validation period; dependent hourly outcomes; empirical scaling, NOT formal conformal guarantee'}
 for split,sl in [('val_check',slice(n,None)),('test',slice(None))]:
  c,y,r=data['val' if split=='val_check' else 'test'];c,y,r=c[sl],y[sl],r[sl];out['evaluation'][split]={'TFT_point_MAE':float(abs(c-y).mean())}
  for label,k in [('uncalibrated',1.),('calibrated',factor)]:
   samples=(c[:,None]+k*r).clip(0);m=metrics(samples,y);lo,hi=np.quantile(samples,[.05,.95],axis=1);m['interval_score90']=float((hi-lo+20*np.maximum(lo-y,0)+20*np.maximum(y-hi,0)).mean());out['evaluation'][split][label]=m
 report[name]=out
Path('runs/paired_diffusion_multiseed/calibration.json').write_text(json.dumps(report,indent=2));print(json.dumps(report))
