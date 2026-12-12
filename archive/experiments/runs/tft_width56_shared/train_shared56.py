"""Hourly Beijing adaptation of shmh40/forecasto3's domain TFT recipe.
Not a reproduction: past-only weather, no static geographic fields, 48 -> 6 h.
"""
import argparse, copy, json, random, time, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
import lightning.pytorch as pl
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint
from pytorch_forecasting import TemporalFusionTransformer, TimeSeriesDataSet
from pytorch_forecasting.data import TorchNormalizer
from pytorch_forecasting.metrics import QuantileLoss
from sklearn.preprocessing import RobustScaler
from train_ozone import read_data


def error(p,y):
    return {'MAE':float(np.abs(p-y).mean()),'RMSE':float(np.sqrt(((p-y)**2).mean())),
            'MAE_by_horizon':np.abs(p-y).mean(0).tolist()}


def prepare(out):
    frames=read_data(Path('data/raw/beijing.zip'))
    df=frames['Nongzhanguan'].copy()
    df.index=pd.to_datetime(df[['year','month','day','hour']])
    df=df.sort_index().asfreq('h')
    names=['O3','NO2','CO','SO2','PM2.5','PM10','TEMP','PRES','DEWP','RAIN','WSPM']
    raw=df[names].astype(float)
    raw.columns=[c.replace('.','_') for c in raw.columns]
    names=list(raw.columns)
    dirs=['N','NNE','NE','ENE','E','ESE','SE','SSE','S','SSW','SW','WSW','W','WNW','NW','NNW']
    a=df.wd.map({s:i*np.pi/8 for i,s in enumerate(dirs)})
    raw['wind_sin']=np.sin(a); raw['wind_cos']=np.cos(a)
    names=list(raw.columns)
    known=['hour_sin','hour_cos','year_sin','year_cos']
    raw['hour_sin']=np.sin(df.index.hour*2*np.pi/24)
    raw['hour_cos']=np.cos(df.index.hour*2*np.pi/24)
    raw['year_sin']=np.sin(df.index.dayofyear*2*np.pi/365.25)
    raw['year_cos']=np.cos(df.index.dayofyear*2*np.pi/365.25)
    train=raw.loc[raw.index<'2015-03-01']
    med=train.median(); center=train.mean(); scale=train.std().clip(lower=.01)
    missing=raw[names].isna().astype('float32').add_suffix('_missing')
    # Fill each context independently below: no ffill across split boundaries.
    filled=raw.fillna(med)
    cols=names+known+list(missing.columns)
    filled=pd.concat([filled,missing],axis=1)
    inputs={}; records={}; truth={}; dates={}
    for split,lo,hi in [('train','2013-03-01','2015-03-01'),
                        ('val','2015-03-01','2016-03-01'),
                        ('test','2016-03-01','2017-03-01')]:
        idx=np.flatnonzero((df.index>=lo)&(df.index<hi))
        # Coprime stride covers every hour, evaluation targets do not overlap.
        stride=5 if split=='train' else 7
        xs=[]; ys=[]; fs=[]; ds=[]
        for start in range(idx[0],idx[-1]-52,stride):
            target=raw.O3.iloc[start+48:start+54].to_numpy()
            if not np.isfinite(target).all() or (target<0).any(): continue
            sample=filled.iloc[start:start+54].copy().reset_index(drop=True)
            sample['series']=str(len(xs)); sample['time_idx']=np.arange(54)
            context=sample.iloc[:48][cols].to_numpy(dtype='float32')
            # Preserve all features, unlike the initial PCA pilot.
            norm_center=np.r_[center[names+known].values,np.zeros(len(names))]
            norm_scale=np.r_[scale[names+known].values,np.ones(len(names))]
            context=(context-norm_center)/norm_scale
            future_time=sample.iloc[48:][known].to_numpy(dtype='float32').ravel()
            xs.append(np.r_[context.ravel(),future_time]); ys.append(target)
            fs.append(sample); ds.append(str(df.index[start+48]))
        inputs[split]=np.asarray(xs,dtype='float32')
        truth[split]=np.asarray(ys,dtype='float32')
        records[split]=pd.concat(fs,ignore_index=True)
        dates[split]=ds
    meta={'station':'Nongzhanguan','context':48,'horizon':6,'features':cols,
          'known_future':known,'unknown_future':names+list(missing.columns),
          'counts':{s:len(v) for s,v in truth.items()},'forecast_dates':dates,
          'protocol':'past observations only; future calendar only; no windows cross split',
          'upstream':'https://github.com/shmh40/forecasto3',
          'upstream_commit':'6cb1771ea287a2a0c7a7410843e78699ff896fed',
          'adaptations':['hourly 48->6 instead of original daily task',
          'no future observed weather','no unavailable static geography',
          'modern pytorch-forecasting; pilot hyperparameters, not paper tuned settings'],
          'imputation_medians':med.to_dict(),'means':center.to_dict(),'std':scale.to_dict()}
    (out/'protocol.json').write_text(json.dumps(meta,indent=2))
    return inputs,truth,records,meta



import functools
_original_tft_init=TemporalFusionTransformer.__init__
@functools.wraps(_original_tft_init)
def _shared_init(self,*args,**kwargs):
    _original_tft_init(self,*args,**kwargs)
    for block in [self.lstm_encoder,self.lstm_decoder]:
        for name in ['weight_ih','weight_hh','bias_ih','bias_hh']:
            setattr(block,name+'_l1',getattr(block,name+'_l0'))
            assert getattr(block,name+'_l1') is getattr(block,name+'_l0')
    print('SHARED_LSTM_INIT_OK',sum(p.numel() for p in self.parameters()),flush=True)
TemporalFusionTransformer.__init__=_shared_init

class Student(nn.Module):
    def __init__(self,d):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(d,128),nn.SiLU(),nn.Linear(128,128),nn.SiLU(),nn.Linear(128,6))
    def forward(self,x): return self.net(x)


def main():
    p=argparse.ArgumentParser(); p.add_argument('--epochs',type=int,default=30)
    p.add_argument('--seed',type=int,default=42); p.add_argument('--out',default='runs/teacher42')
    a=p.parse_args(); out=Path(a.out); out.mkdir(parents=True,exist_ok=True)
    pl.seed_everything(a.seed,workers=True); torch.set_num_threads(2); torch.backends.mkldnn.enabled=False
    xs,ys,frames,meta=prepare(out)
    known=meta['known_future']; unknown=meta['unknown_future']
    dataset=TimeSeriesDataSet(frames['train'],time_idx='time_idx',target='O3',group_ids=['series'],
        min_encoder_length=48,max_encoder_length=48,min_prediction_length=6,max_prediction_length=6,
        time_varying_known_reals=known,time_varying_unknown_reals=unknown,
        target_normalizer=TorchNormalizer(method='robust',center=True),
        scalers={c:RobustScaler() for c in known+unknown if c!='O3'},
        add_relative_time_idx=True,add_target_scales=True,add_encoder_length=True)
    datasets={'train':dataset}
    for s in ['val','test']:
        datasets[s]=TimeSeriesDataSet.from_dataset(dataset,frames[s],stop_randomization=True)
    loaders={s:d.to_dataloader(train=s=='train',batch_size=16,num_workers=0)
             for s,d in datasets.items()}
    teacher=TemporalFusionTransformer.from_dataset(dataset,learning_rate=3e-4,hidden_size=56,
        lstm_layers=2,attention_head_size=4,dropout=.1,hidden_continuous_size=14,
        optimizer='adam',output_size=1,loss=QuantileLoss(quantiles=[0.5]),log_interval=-1,
        reduce_on_plateau_patience=3)
    check=ModelCheckpoint(dirpath=str(out/'checkpoints'),filename='teacher-best',monitor='val_loss',mode='min',save_top_k=1,save_last=True)
    trainer=pl.Trainer(max_epochs=a.epochs,min_epochs=25,accelerator='cpu',devices=1,logger=False,
        enable_progress_bar=False,enable_model_summary=False,gradient_clip_val=.1,accumulate_grad_batches=8,
        callbacks=[check,EarlyStopping(monitor='val_loss',patience=12,mode='min')],
        deterministic=False,num_sanity_val_steps=1)
    start=time.time(); trainer.fit(teacher,loaders['train'],loaders['val'],ckpt_path=(str(out/'checkpoints'/'last.ckpt') if (out/'checkpoints'/'last.ckpt').exists() else (str(max((out/'checkpoints').glob('*.ckpt'),key=lambda p:p.stat().st_mtime)) if list((out/'checkpoints').glob('*.ckpt')) else None)),weights_only=False)
    teacher=TemporalFusionTransformer.load_from_checkpoint(check.best_model_path).cpu().eval()
    # Verify unknown decoder values cannot change the forecast.
    xx,_=next(iter(loaders['val'])); xx={k:v.cpu() if torch.is_tensor(v) else v for k,v in xx.items()}
    changed={k:v.clone() if torch.is_tensor(v) else v for k,v in xx.items()}
    for col in unknown:
        j=teacher.hparams.x_reals.index(col)
        changed['decoder_cont'][:,:,j]=torch.randn_like(changed['decoder_cont'][:,:,j])*50
    with torch.no_grad():
        before=teacher(xx).prediction; after=teacher(changed).prediction
    delta=float((before-after).abs().max())
    assert delta<1e-5, f'Future unknown feature leakage: {delta}'
    print('DECODER_LEAKAGE_CHECK_OK',delta,flush=True)
    # Train an undistilled MLP on exactly the same information and quantile-independent point objective.
    torch.manual_seed(a.seed)
    student=Student(xs['train'].shape[1]).cpu()
    opt=torch.optim.AdamW(student.parameters(),lr=3e-4,weight_decay=1e-4)
    tx=torch.tensor(xs['train'],device='cpu'); vy=torch.tensor(xs['val'],device='cpu')
    mu=float(ys['train'].mean()); sd=float(ys['train'].std())
    ty=torch.tensor((ys['train']-mu)/sd,device='cpu')
    best=float('inf')
    for step in range(2000):
        i=torch.randint(len(tx),(128,),device='cpu')
        loss=(student(tx[i])-ty[i]).abs().mean()
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(student.parameters(),1);opt.step()
        if (step+1)%100==0:
            with torch.no_grad(): pv=student(vy).cpu().numpy()*sd+mu
            e=error(pv,ys['val'])['MAE']
            if e<best:
                best=e; torch.save(student.state_dict(),out/'student-baseline.pt')
    student.load_state_dict(torch.load(out/'student-baseline.pt',weights_only=True));student.eval()
    results={'config':vars(a),'counts':meta['counts'],'teacher_parameters':sum(p.numel() for p in teacher.parameters()),
             'student_parameters':sum(p.numel() for p in student.parameters()),
             'best_teacher_val_loss':float(check.best_model_score),'decoder_leakage_delta':delta,
             'elapsed_seconds':time.time()-start,'splits':{}}
    qlevels=np.asarray(teacher.loss.quantiles)
    cache={}
    def inference(split):
        # Explicit sample IDs avoid group lexicographic ordering mismatching truth.
        dl=datasets[split].to_dataloader(train=False,batch_size=16,num_workers=0)
        allq=[]; ids=[]; hs=[]
        hook_features=[]
        h=teacher.output_layer.register_forward_pre_hook(lambda module,args:hook_features.append(args[0].detach().cpu().numpy()))
        with torch.no_grad():
            for batch,_ in dl:
                ids.extend(datasets[split].x_to_index(batch)['series'].astype(int).tolist())
                batch={k:v.cpu() if torch.is_tensor(v) else v for k,v in batch.items()}
                allq.append(teacher(batch).prediction.cpu().numpy())
        h.remove()
        order=np.argsort(ids)
        assert np.array_equal(np.sort(ids),np.arange(len(ys[split])))
        return np.concatenate(allq)[order].clip(0),np.concatenate(hook_features)[order]
    for s in ['train','val','test']:
        quant,hidden=inference(s)
        with torch.no_grad(): sp=student(torch.tensor(xs[s],device='cpu')).cpu().numpy()*sd+mu
        median=quant[:,:,np.argmin(abs(qlevels-.5))]
        # Boundary O3 is imputed with a train median when unavailable.
        last=frames[s].groupby('series',sort=False).nth(47)['O3'].to_numpy()
        day=frames[s].groupby('series',sort=False).apply(lambda g:g.O3.iloc[24:30].to_numpy(),include_groups=False)
        previous_day=np.stack(day.to_list())
        # groupby(sort=False) follows construction order, which is numeric IDs.
        scores={'persistence':error(np.repeat(last[:,None],6,1),ys[s]),
                'previous_day':error(previous_day,ys[s]),'student':error(sp.clip(0),ys[s]),
                'teacher':error(median,ys[s])}
        diff=ys[s][:,:,None]-quant
        scores['teacher']['mean_pinball']=float(np.maximum(qlevels*diff,(qlevels-1)*diff).mean())
        lo=quant[:,:,np.argmin(abs(qlevels-.1))];hi=quant[:,:,np.argmin(abs(qlevels-.9))]
        scores['teacher']['coverage80']=float(((ys[s]>=lo)&(ys[s]<=hi)).mean())
        scores['teacher']['width80']=float((hi-lo).mean())
        scores['teacher']['quantile_crossing_fraction']=float((np.diff(quant,axis=-1)<0).mean())
        results['splits'][s]=scores
        np.savez_compressed(out/(s+'_teacher_targets.npz'),x=xs[s],truth=ys[s],teacher_quantiles=quant,
            teacher_hidden=hidden,student=sp,quantile_levels=qlevels)
    results['teacher_passes_validation']=results['splits']['val']['teacher']['MAE']<results['splits']['val']['student']['MAE']
    results['teacher_passes_test']=results['splits']['test']['teacher']['MAE']<results['splits']['test']['student']['MAE']
    results['limitations']=['single station and seed','no original static geographic features',
        'past-only weather, no NWP forecast inputs','modern-library adaptation, not paper reproduction',
        'selection is validation-based; test is reporting only; no causal claims']
    dataset.save(out/'dataset.pkl')
    (out/'metrics.json').write_text(json.dumps(results,indent=2))
    print('FINAL '+json.dumps(results),flush=True)


if __name__=='__main__': main()
