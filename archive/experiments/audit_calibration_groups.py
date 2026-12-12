import json,numpy as np,pandas as pd
from pathlib import Path
from train_ozone import metrics
meta=json.loads(Path('runs/tft_width56_shared/width56/protocol.json').read_text());dates=pd.to_datetime(meta['forecast_dates']['test']);times=np.array([d+pd.to_timedelta(np.arange(6),unit='h') for d in dates]);months=pd.DatetimeIndex(times.ravel()).month.to_numpy()
a=np.load('runs/tft_width56_shared/width56/test_teacher_targets.npz');c=a['teacher_quantiles'][:,:,0].astype(float);y=a['truth'].astype(float);train=np.load('runs/tft_width56_shared/width56/train_teacher_targets.npz')['truth'];thresholds={str(q):float(np.quantile(train,q)) for q in [.75,.9,.95]}
yf=y.reshape(-1,1);masks={'all':np.ones(y.size,dtype=bool)}
for h in range(6):masks['hour_'+str(h+1)]=np.tile(np.arange(6),len(y))==h
for name,mm in [('spring',[3,4,5]),('summer',[6,7,8]),('autumn',[9,10,11]),('winter',[12,1,2])]:masks[name]=np.isin(months,mm)
for q,t in thresholds.items():masks['high_'+q]=y.ravel()>=t
masks['below_q90']=y.ravel()<thresholds['0.9']
cal=json.loads(Path('runs/paired_diffusion_multiseed/calibration.json').read_text());runs=[]
for seed in [42,43,44]:
 name=f'loop_diffusion_paired{seed}';b=np.load('runs/'+name+'/test_samples.npz');assert np.array_equal(b['truth'],y);s=b['samples'].astype(float);factor=cal[name]['factor'];r=s-np.median(s,axis=1)[:,None];v=(c[:,None]+factor*r).clip(0);flat=v.transpose(0,2,1).reshape(-1,v.shape[1],1);scores={}
 for group,mask in masks.items():
  m=metrics(flat[mask],yf[mask]);lo,hi=np.quantile(flat[mask],[.05,.95],axis=1);m['interval_score90']=float((hi-lo+20*np.maximum(lo-yf[mask],0)+20*np.maximum(yf[mask]-hi,0)).mean());m['count']=int(mask.sum());m['below_interval_fraction']=float((yf[mask]<lo).mean());m['above_interval_fraction']=float((yf[mask]>hi).mean());scores[group]=m
 runs.append({'seed':seed,'groups':scores})
agg={g:{'count':int(mask.sum()),**{k:{'mean':float(np.mean([r['groups'][g][k] for r in runs])),'std':float(np.std([r['groups'][g][k] for r in runs],ddof=1))} for k in ['coverage90','width90','CRPS','interval_score90','below_interval_fraction','above_interval_fraction']}} for g,mask in masks.items()}
report={'thresholds_train':thresholds,'season_assignment':'target hour meteorological season: MAM/JJA/SON/DJF','models_fixed':True,'calibration_refit':False,'limitations':'high-value groups conditioned on realized outcomes; no conditional coverage guarantee; hourly observations dependent; historical test inspected','runs':runs,'aggregate':agg}
Path('runs/paired_diffusion_multiseed/group_audit.json').write_text(json.dumps(report,indent=2))
for g,v in agg.items():print(g,'n',v['count'],'cov',round(v['coverage90']['mean']*100,2),'std_pp',round(v['coverage90']['std']*100,2),'width',round(v['width90']['mean'],2),'CRPS',round(v['CRPS']['mean'],3),'below',round(v['below_interval_fraction']['mean']*100,2),'above',round(v['above_interval_fraction']['mean']*100,2))
print('THRESHOLDS',thresholds)
