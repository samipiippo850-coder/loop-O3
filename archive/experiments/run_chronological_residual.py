import os,json,subprocess
from pathlib import Path
root=Path('runs/chrono_residual_v1');root.mkdir(exist_ok=True)
source=Path('runs/tft_loop_mid_v1/train_shared64.py').read_text().replace('hidden_size=64','hidden_size=56').replace('hidden_continuous_size=16','hidden_continuous_size=14')
# Rebuild internal temporal partitions using original training-period windows only.
block="""
    base_x,base_y,base_frames,base_meta=xs,ys,frames,meta
    forecast_dates=pd.to_datetime(base_meta['forecast_dates']['train'])
    windows=base_frames['train'].copy();xs={};ys={};frames={}
    bounds={'train':('2013-03-01','2014-06-01'),'val':('2014-06-03','2014-09-01'),'test':('2014-09-03','2015-03-01')}
    for split,(lo,hi) in bounds.items():
        # Ensure the complete 48h history and 6h target stay inside each interval.
        mask=(forecast_dates-pd.Timedelta(hours=48)>=pd.Timestamp(lo))&(forecast_dates+pd.Timedelta(hours=5)<pd.Timestamp(hi))
        ids=np.flatnonzero(mask);xs[split]=base_x['train'][ids];ys[split]=base_y['train'][ids]
        chunks=[]
        for j,i in enumerate(ids):
            chunk=windows.loc[windows['series']==str(i)].copy();chunk['series']=str(j);chunks.append(chunk)
        frames[split]=pd.concat(chunks,ignore_index=True)
    meta=dict(base_meta);meta['counts']={s:len(y) for s,y in ys.items()};meta['chronological_bounds']=bounds
    (out/'chronological_protocol.json').write_text(json.dumps(meta,indent=2))
"""
source=source.replace('xs,ys,frames,meta=prepare(out)','xs,ys,frames,meta=prepare(out)\n'+block)
# Original preprocessing statistics use all original training period; recompute via prepare input truncation.
source=source.replace("train=raw.loc[raw.index<'2015-03-01']","train=raw.loc[raw.index<'2014-06-01']")
# prepare is local in this standalone script, so the early-period statistics apply.
source=source.replace('save_top_k=1)','save_top_k=1,save_last=True)')
script=root/'train_chrono_tft.py';script.write_text(source)
protocol={'purpose':'strict chronological holdout residual diagnostic','predictor_train_end':'2014-06-01','predictor_validation':'2014-06-03 to 2014-09-01','residual_holdout':'2014-09-03 to 2015-03-01','known_limitation':'smaller predictor training set and fewer residual examples than full-period baseline; early model will be used for its own held-out residuals','stage':'predictor first, diffusion follows after verification'}
(root/'protocol.json').write_text(json.dumps(protocol,indent=2))
if not (root/'predictor/metrics.json').exists():
 with (root/'predictor.log').open('a') as log:
  p=subprocess.run(['teacher-env/bin/python','-u',str(script),'--epochs','100','--out',str(root/'predictor')],stdout=log,stderr=subprocess.STDOUT,env={**os.environ,'PYTHONPATH':str(Path.cwd())})
 if p.returncode:raise RuntimeError(p.returncode)
print('CHRONO_PREDICTOR_DONE',flush=True)
