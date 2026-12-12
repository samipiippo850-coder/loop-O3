import json,numpy as np
from pathlib import Path
from train_ozone import metrics
out={}
for model in ['loop_diffusion_paired42','loop_diffusion_v42']:
 out[model]={}
 for split in ['val','test']:
  a=np.load('runs/tft_width56_shared/width56/'+split+'_teacher_targets.npz');b=np.load('runs/'+model+'/'+split+'_samples.npz');assert np.array_equal(a['truth'],b['truth'])
  c=a['teacher_quantiles'][:,:,0].astype(float);y=b['truth'].astype(float);s=b['samples'].astype(float);centered=s-np.median(s,axis=1)[:,None]+c[:,None]
  result={'TFT_MAE':float(abs(c-y).mean()),'variants':{}}
  for name,v in [('original',s),('recentered_unclipped',centered),('recentered_nonnegative',centered.clip(0))]:
   score=metrics(v,y);lo,hi=np.quantile(v,[.05,.95],axis=1);score['interval_score90']=float((hi-lo+20*np.maximum(lo-y,0)+20*np.maximum(y-hi,0)).mean());score['negative_fraction']=float((v<0).mean());score['median_delta_from_TFT']=float(abs(np.median(v,axis=1)-c).max());result['variants'][name]=score
  assert result['variants']['recentered_unclipped']['median_delta_from_TFT']<1e-8
  assert np.allclose(np.diff(np.quantile(s,[.05,.95],axis=1),axis=0),np.diff(np.quantile(centered,[.05,.95],axis=1),axis=0))
  out[model][split]=result
Path('runs/recentered_generation_review.json').write_text(json.dumps(out,indent=2));print(json.dumps(out))
