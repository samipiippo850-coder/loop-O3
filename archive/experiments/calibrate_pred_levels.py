import json,numpy as np,pandas as pd
from pathlib import Path
from train_ozone import metrics
meta=json.loads(Path('runs/tft_width56_shared/width56/protocol.json').read_text());train=np.load('runs/tft_width56_shared/width56/train_teacher_targets.npz')['truth'];thresholds={str(q):float(np.quantile(train,q)) for q in [.9,.95]}
def season_matrix(split):
 dates=pd.to_datetime(meta['forecast_dates'][split]);months=pd.DatetimeIndex(np.array([d+pd.to_timedelta(np.arange(6),unit='h') for d in dates]).ravel()).month.to_numpy().reshape(-1,6)
 return np.select([np.isin(months,[3,4,5]),np.isin(months,[6,7,8]),np.isin(months,[9,10,11])],[0,1,2],default=3)
def empirical(x):
 a=np.sort(x.ravel());return float(max(0,a[min(len(a)-1,int(np.ceil((len(a)+1)*.95))-1)]))
rows=[]
for seed in [42,43,44]:
 data={}
 for split in ['val','test']:
  a=np.load('runs/tft_width56_shared/width56/'+split+'_teacher_targets.npz');b=np.load(f'runs/loop_diffusion_paired{seed}/'+split+'_samples.npz');c=a['teacher_quantiles'][:,:,0].astype(float);y=a['truth'].astype(float);s=b['samples'].astype(float);assert np.array_equal(b['truth'],y);r=s-np.median(s,axis=1)[:,None];r=np.concatenate([r,np.zeros_like(c[:,None])],axis=1);data[split]=(c,y,r,season_matrix(split))
 n=len(data['val'][0])//2
 edges=np.quantile(data['val'][0][:n],[.5,.8,.95]);assert np.all(np.diff(edges)>0)
 data={split:(c,y,r,np.digitize(c,edges)) for split,(c,y,r,_) in data.items()}
 c,y,r,seas=(v[:n] for v in data['val']);lo,hi=np.quantile(r,[.05,.95],axis=1);ls=(c-y)/np.maximum(-lo,.1);us=(y-c)/np.maximum(hi,.1);glob=(empirical(ls),empirical(us));factors={};counts={}
 for season in range(4):
  mask=seas==season;counts[season]=int(mask.sum());factors[season]=(empirical(ls[mask]),empirical(us[mask])) if mask.sum()>=100 else glob
 row={'seed':seed,'global':glob,'season_factors':factors,'calibration_counts':counts,'prediction_bin_edges':edges.tolist(),'evaluation':{}}
 for split in ['val','test']:
  c,y,r,seas=data[split];eligible=np.ones(y.shape,dtype=bool)
  if split=='val':eligible[:n]=False
  masks={'all':eligible,**{name:eligible&(seas==j) for j,name in enumerate(['pred_low','pred_mid','pred_high','pred_top'])},'summer':eligible&(season_matrix(split)==1),'high90':eligible&(y>=thresholds['0.9']),'high95':eligible&(y>=thresholds['0.95'])};row['evaluation'][split]={}
  for mode in ['global','pred_level']:
   lower=np.full(c.shape,glob[0]);upper=np.full(c.shape,glob[1])
   if mode=='pred_level':
    for j,(l,u) in factors.items():lower[seas==j]=l;upper[seas==j]=u
   v=(c[:,None]+np.where(r<0,r*lower[:,None],r*upper[:,None])).clip(0);assert np.allclose(np.median(v,axis=1),c);flat=v.transpose(0,2,1).reshape(-1,129,1);yf=y.reshape(-1,1);row['evaluation'][split][mode]={}
   for group,mask in masks.items():
    mask=mask.ravel()
    if not mask.any():continue
    z=flat[mask];yy=yf[mask];m=metrics(z,yy);lo,hi=np.quantile(z,[.05,.95],axis=1);m['interval_score90']=float((hi-lo+20*np.maximum(lo-yy,0)+20*np.maximum(yy-hi,0)).mean());m['count']=int(mask.sum());m['above']=float((yy>hi).mean());row['evaluation'][split][mode][group]=m
 rows.append(row)
agg={}
for split in ['val','test']:
 agg[split]={}
 for mode in ['global','pred_level']:
  agg[split][mode]={}
  for group in rows[0]['evaluation'][split][mode]:
   vs=[r['evaluation'][split][mode][group] for r in rows];agg[split][mode][group]={'count':vs[0]['count'],**{k:float(np.mean([v[k] for v in vs])) for k in ['MAE','CRPS','coverage90','width90','interval_score90','above']}}
report={'protocol':'fixed TFT and 3 diffusions; first603 validation windows only; TFT prediction bins at calibration .5/.8/.95 quantiles; >=100 target hours per bin otherwise global fallback; common129 ensemble; no test fitting; exploratory','thresholds':thresholds,'runs':rows,'aggregate':agg}
Path('runs/paired_diffusion_multiseed/pred_level_review.json').write_text(json.dumps(report,indent=2));print('FACTORS',[(r['seed'],r['season_factors'],r['calibration_counts']) for r in rows]);print(json.dumps(agg))
