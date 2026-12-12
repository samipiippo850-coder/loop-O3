import json,numpy as np,torch
from pathlib import Path
from train_ozone import metrics
from distill_drift import energy_score
torch.set_num_threads(4)
root=Path('runs/generator_attribution');root.mkdir(exist_ok=True);rows=[]
def empirical(v):
 s=np.sort(v.ravel());return float(max(0,s[min(len(s)-1,int(np.ceil((len(s)+1)*.95))-1)]))
def evaluate(s,y,c):
 m=metrics(s,y);med=np.median(s,axis=1);lo,hi=np.quantile(s,[.05,.95],axis=1);vs=[]
 for i in range(6):
  for j in range(i+1,6):vs.append((abs(y[:,i]-y[:,j])**.5-(abs(s[:,:,i]-s[:,:,j])**.5).mean(1))**2)
 m.update({'TFT_point_MAE':float(abs(c-y).mean()),'interval_score90':float((hi-lo+20*np.maximum(lo-y,0)+20*np.maximum(y-hi,0)).mean()),'energy_score':float(energy_score(torch.tensor(s),torch.tensor(y))),'variogram':float(np.stack(vs).mean()),'peak_MAE':float(abs(np.median(s.max(2),axis=1)-y.max(1)).mean()),'increment_MAE':float(abs(np.diff(med,axis=1)-np.diff(y,axis=1)).mean()),'peak_hour_accuracy':float((med.argmax(1)==y.argmax(1)).mean()),'total_variation':float(abs(np.diff(s,axis=2)).sum(2).mean()),'mean_absolute_median_shift':float(abs(med-c).mean())})
 return m
for seed in [42,43,44,45]:
 for arm in ['baseline','single_residual','shared_loop2','independent2']:
  p=(Path('runs/generator_single_residual')/f'seed{seed}') if arm=='single_residual' else Path(f'runs/generator_loop_ablation{seed}')/arm;training=json.loads((p/'metrics.json').read_text());data={}
  for split in ['val','test']:
   a=np.load('runs/tft_width56_shared/width56/'+split+'_teacher_targets.npz');b=np.load(p/(split+'_samples.npz'));c=a['teacher_quantiles'][:,:,0].astype(float);y=a['truth'].astype(float);assert np.array_equal(y,b['truth']);s=b['samples'].astype(float);median=np.median(s,axis=1);s=np.concatenate([s,median[:,None]],axis=1);r=s-median[:,None];data[split]=(c,y,s,r)
  n=len(data['val'][0])//2;c,y,s,r=(v[:n] for v in data['val']);lo,hi=np.quantile(r,[.05,.95],axis=1);lower=empirical((c-y)/np.maximum(-lo,.1));upper=empirical((y-c)/np.maximum(hi,.1))
  row={'seed':seed,'arm':arm,'parameters':training['parameters'],'epochs_steps':training['steps_run'],'reached_cap':training['reached_cap'],'lower_factor':lower,'upper_factor':upper,'evaluation':{}}
  for split in ['val','test']:
   c,y,s,r=data[split]
   if split=='val':c,y,s,r=(v[n:] for v in [c,y,s,r])
   row['evaluation'][split]={}
   for variant,v in [('raw',s),('centered',(c[:,None]+r).clip(0)),('asymmetric',(c[:,None]+np.where(r<0,lower*r,upper*r)).clip(0))]:
    assert np.isfinite(v).all()
    if variant!='raw':assert np.allclose(np.median(v,axis=1),c)
    row['evaluation'][split][variant]=evaluate(v,y,c)
  rows.append(row);print('EVALUATED',seed,arm,flush=True)
agg={}
for arm in ['baseline','single_residual','shared_loop2','independent2']:
 agg[arm]={}
 for split in ['val','test']:
  agg[arm][split]={}
  for variant in ['raw','centered','asymmetric']:
   selected=[r['evaluation'][split][variant] for r in rows if r['arm']==arm];agg[arm][split][variant]={k:{'mean':float(np.mean([v[k] for v in selected])),'std':float(np.std([v[k] for v in selected],ddof=1))} for k in selected[0]}
report={'protocol':'fixed TFT and data; generator seeds42/43/44/45; same129 ensemble (128 samples plus their median) for all arms and variants; each run calibrates validation first603; val report latter604 only; no test fitting; no inference-speed testing yet; historical exploratory','runs':rows,'aggregate':agg}
(root/'summary.json').write_text(json.dumps(report,indent=2))
for arm,v in agg.items():
 for variant,m in v['test'].items():print('RESULT',arm,variant,{k:round(m[k]['mean'],5) for k in ['MAE','CRPS','coverage90','width90','interval_score90','energy_score','variogram','peak_MAE','increment_MAE']},flush=True)
