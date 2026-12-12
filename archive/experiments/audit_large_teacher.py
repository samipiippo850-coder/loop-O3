import json,hashlib,copy
from pathlib import Path
import numpy as np,pandas as pd,torch
from pytorch_forecasting import TemporalFusionTransformer,TimeSeriesDataSet
from pytorch_forecasting.data import TorchNormalizer
from sklearn.preprocessing import RobustScaler
from train_teacher import prepare
root=Path('runs/teacher_large_mae42');out=root/'leakage_audit';out.mkdir(exist_ok=True)
torch.set_num_threads(4)
xs,ys,frames,meta=prepare(out);ds=torch.load(root/'dataset.pkl',map_location='cpu',weights_only=False)
ck=next((root/'checkpoints').glob('*.ckpt'));model=TemporalFusionTransformer.load_from_checkpoint(str(ck)).cuda().eval()
report={'split_boundaries':{},'fitted_scalers':{},'perturbation':{},'cache_alignment':{},'checkpoint_sha256':hashlib.sha256(ck.read_bytes()).hexdigest()}
sets={}
for split,lo,hi in [('train','2013-03-01','2015-03-01'),('val','2015-03-01','2016-03-01'),('test','2016-03-01','2017-03-01')]:
 dates=pd.to_datetime(meta['forecast_dates'][split]);earliest=dates.min()-pd.Timedelta(hours=48);latest=dates.max()+pd.Timedelta(hours=5)
 assert earliest>=pd.Timestamp(lo) and latest<pd.Timestamp(hi)
 targets=set(t for date in dates for t in pd.date_range(date,periods=6,freq='h'));sets[split]=targets
 if split!='train':assert len(targets)==len(dates)*6
 report['split_boundaries'][split]={'context_start':str(earliest),'last_target':str(latest),'windows':len(dates),'unique_target_hours':len(targets)}
 cache=np.load(root/(split+'_teacher_targets.npz'));assert np.array_equal(cache['x'],xs[split]) and np.array_equal(cache['truth'],ys[split])
 dataset=ds if split=='train' else TimeSeriesDataSet.from_dataset(ds,frames[split],stop_randomization=True)
 delta=0.;cache_delta=0.;ids=[];preds=[]
 with torch.no_grad():
  for batch,_ in dataset.to_dataloader(train=False,batch_size=128,num_workers=0):
   ids.extend(dataset.x_to_index(batch)['series'].astype(int).tolist());x={k:v.cuda() if torch.is_tensor(v) else v for k,v in batch.items()};changed={k:v.clone() if torch.is_tensor(v) else copy.deepcopy(v) for k,v in x.items()}
   for col in meta['unknown_future']:changed['decoder_cont'][:,:,model.hparams.x_reals.index(col)]=torch.randn_like(changed['decoder_cont'][:,:,0])*1000
   changed['decoder_target']=torch.randn_like(changed['decoder_target'])*1000
   a=model(x).prediction;b=model(changed).prediction;delta=max(delta,float((a-b).abs().max()));preds.append(a.cpu().numpy())
 assert delta<1e-5
 order=np.argsort(ids);assert np.array_equal(np.sort(ids),np.arange(len(ys[split])))
 pp=np.concatenate(preds)[order].clip(0);cache_delta=float(abs(pp-cache['teacher_quantiles']).max());assert cache_delta<1e-4
 report['perturbation'][split]={'all_unknown_future_and_decoder_target_max_delta':delta,'evaluated_windows':len(ids)};report['cache_alignment'][split]={'max_prediction_delta':cache_delta,'inputs_truth_exact':True}
assert not(sets['train']&sets['val'] or sets['train']&sets['test'] or sets['val']&sets['test'])
params=ds.get_parameters();norm=TorchNormalizer(method='robust',center=True).fit(frames['train']['O3'].to_numpy())
for attr in ['center_','scale_']:assert np.allclose(getattr(norm,attr),getattr(ds.target_normalizer,attr))
report['target_normalizer_train_only_verified']=True
for col,scaler in params['scalers'].items():
 if scaler is None:continue
 if col in frames['train'] and hasattr(scaler,'center_'):
  expected=RobustScaler().fit(frames['train'][[col]])
  assert np.allclose(scaler.center_,expected.center_) and np.allclose(scaler.scale_,expected.scale_)
  report['fitted_scalers'][col]='matches train windows only'
report['decoder_real_names']=list(model.decoder_variables);report['static_variables']=list(model.static_variables)
report['selection_monitor']='val_loss; checkpoint and early stopping do not use test';report['research_limitation']='historical test repeatedly inspected during prior model development; not an untouched confirmatory holdout'
(out/'audit.json').write_text(json.dumps(report,indent=2));print('AUDIT_PASS',json.dumps(report),flush=True)
