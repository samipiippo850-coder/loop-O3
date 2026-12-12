import json,numpy as np,pandas as pd
from pathlib import Path
from train_ozone import metrics
meta=json.loads(Path('runs/tft_width56_shared/width56/protocol.json').read_text());thresholds={str(q):float(np.quantile(np.load('runs/tft_width56_shared/width56/train_teacher_targets.npz')['truth'],q)) for q in [.9,.95]}
def quantile(x,p):
 a=np.sort(x.ravel());return float(max(0,a[min(len(a)-1,int(np.ceil((len(a)+1)*p))-1)]))
rows=[]
for seed in [42,43,44]:
 data={}
 for split in ['val','test']:
  a=np.load('runs/tft_width56_shared/width56/'+split+'_teacher_targets.npz');b=np.load(f'runs/loop_diffusion_paired{seed}/'+split+'_samples.npz');assert np.array_equal(a['truth'],b['truth']);c=a['teacher_quantiles'][:,:,0].astype(float);y=a['truth'].astype(float);s=b['samples'].astype(float);r=s-np.median(s,axis=1)[:,None]
  # Common 129-member diagnostic ensemble: add one zero residual to all arms.
  r=np.concatenate([r,np.zeros_like(c[:,None])],axis=1);assert np.allclose(np.median(r,axis=1),0)
  data[split]=(c,y,r)
 n=len(data['val'][0])//2;c,y,r=(v[:n] for v in data['val']);lo,hi=np.quantile(r,[.05,.95],axis=1);left=(c-y)/np.maximum(-lo,.1);right=(y-c)/np.maximum(hi,.1)
 symmetric=quantile(np.maximum(left,right),.9);lower=quantile(left,.95);upper=quantile(right,.95)
 row={'seed':seed,'symmetric':symmetric,'lower':lower,'upper':upper,'evaluation':{}}
 for split in ['val','test']:
  c,y,r=data[split];dates=pd.to_datetime(meta['forecast_dates'][split]);months=pd.DatetimeIndex(np.array([d+pd.to_timedelta(np.arange(6),unit='h') for d in dates]).ravel()).month.to_numpy()
  eligible=np.ones(y.shape,dtype=bool)
  if split=='val':eligible[:n]=False
  groups={'all':eligible,'summer':eligible&np.isin(months,[6,7,8]).reshape(y.shape),'high90':eligible&(y>=thresholds['0.9']),'high95':eligible&(y>=thresholds['0.95'])}
  row['evaluation'][split]={}
  for mode,l,u in [('symmetric',symmetric,symmetric),('asymmetric',lower,upper)]:
   samples=(c[:,None]+np.where(r<0,l*r,u*r)).clip(0);assert np.allclose(np.median(samples,axis=1),c)
   flat=samples.transpose(0,2,1).reshape(-1,129,1);yf=y.reshape(-1,1);row['evaluation'][split][mode]={}
   for group,mask in groups.items():
    mask=mask.ravel()
    if not mask.any():continue
    v=flat[mask];truth=yf[mask];m=metrics(v,truth);lo,hi=np.quantile(v,[.05,.95],axis=1);m['interval_score90']=float((hi-lo+20*np.maximum(lo-truth,0)+20*np.maximum(truth-hi,0)).mean());m['above']=float((truth>hi).mean());m['below']=float((truth<lo).mean());m['count']=int(mask.sum());m['TFT_MAE']=float(abs(c.reshape(-1,1)[mask]-truth).mean());row['evaluation'][split][mode][group]=m
 rows.append(row)
agg={}
for split in ['val','test']:
 agg[split]={}
 for mode in ['symmetric','asymmetric']:
  agg[split][mode]={}
  for group in rows[0]['evaluation'][split][mode]:
   values=[r['evaluation'][split][mode][group] for r in rows];agg[split][mode][group]={'count':values[0]['count'],**{k:float(np.mean([v[k] for v in values])) for k in ['MAE','CRPS','coverage90','width90','interval_score90','above','below']}}
report={'protocol':'fixed model and data; validation first603 only; two tail factors target5% each; same129 samples all arms including one deterministic center; no test fitting; empirical, no formal guarantee','thresholds':thresholds,'runs':rows,'aggregate':agg}
Path('runs/paired_diffusion_multiseed/asymmetric_review.json').write_text(json.dumps(report,indent=2));print('FACTORS',[(r['seed'],r['symmetric'],r['lower'],r['upper']) for r in rows]);print(json.dumps(agg))
