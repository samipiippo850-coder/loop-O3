import os
os.environ['OMP_NUM_THREADS']='4'
import json,time,math,warnings
from pathlib import Path
import numpy as np,torch
from torch import nn
import torch.nn.functional as F
warnings.filterwarnings('ignore',message='RNN module weights')
from train_teacher import prepare,TimeSeriesDataSet,TemporalFusionTransformer
exec(Path('runs/tft_width56_shared/train_shared56.py').read_text().split('class Student(nn.Module):')[0])
torch.set_num_threads(4)
assert torch.cuda.is_available()
root=Path('runs/generator_gpu_benchmark');root.mkdir(exist_ok=True)
xs,ys,frames,meta=prepare(root)
ds=torch.load('runs/tft_width56_shared/width56/dataset.pkl',map_location='cpu',weights_only=False)
testds=TimeSeriesDataSet.from_dataset(ds,frames['test'],stop_randomization=True)
batch,_=next(iter(testds.to_dataloader(train=False,batch_size=32,num_workers=0)))
ids=testds.x_to_index(batch)['series'].astype(int).to_numpy();gpu_batch={k:v.cuda() if torch.is_tensor(v) else v for k,v in batch.items()}
predictor=TemporalFusionTransformer.load_from_checkpoint('runs/tft_width56_shared/width56/checkpoints/teacher-best.ckpt',map_location='cpu').cuda().eval();captured=[]
hook=predictor.output_layer.register_forward_pre_hook(lambda module,args:captured.append(args[0]))
cache=np.load('runs/tft_width56_shared/width56/test_teacher_targets.npz');cal=json.loads(Path('runs/generator_full_ablation/summary.json').read_text());models={};stats={};factors={}
for arm in ['baseline','shared_loop2','independent2']:
 p=Path('runs/generator_loop_ablation42')/arm;s=Path(f'runs/generator_loop_ablation42/train_{arm}.py').read_text();exec(s[s.index('class Denoiser'):s.index('model=Denoiser()')])
 model=Denoiser().cuda().eval();model.load_state_dict(torch.load(p/'denoiser.pt',map_location='cuda',weights_only=True));models[arm]=model
 st=torch.load(p/'pipeline_metadata.pt',map_location='cpu',weights_only=False);stats[arm]={k:v.cuda() if torch.is_tensor(v) else v for k,v in st.items()}
 row=next(r for r in cal['runs'] if r['seed']==42 and r['arm']==arm);factors[arm]=(row['lower_factor'],row['upper_factor'])
@torch.inference_mode()
def predict(x):
 captured.clear();center=predictor(x).prediction[:,:,0].clamp_min(0);hidden=captured[-1];return center,hidden
with torch.inference_mode():
 center,hidden=predict(gpu_batch);delta=float((center-torch.tensor(cache['teacher_quantiles'][ids,:,0],device='cuda')).abs().max());hdelta=float((hidden-torch.tensor(cache['teacher_hidden'][ids],device='cuda')).abs().max());print('CACHE_CHECK',delta,hdelta,flush=True);assert delta<.05 and hdelta<.001
@torch.inference_mode()
def sample(arm,c):
 st=stats[arm];c=(c-st['context_mean'])/st['context_std'];n=len(c);k=128;c=c[:,None].expand(-1,k,-1,-1).reshape(n*k,6,56);x=torch.randn(n*k,6,device='cuda');ab=st['alpha_bar'];model=models[arm]
 for t in range(100,0,-5):
  prev=max(t-5,0);v=model(x,torch.full((len(x),),t/100,device='cuda'),c);x0=ab[t].sqrt()*x-(1-ab[t]).sqrt()*v;eps=(1-ab[t]).sqrt()*x+ab[t].sqrt()*v;x=ab[prev].sqrt()*x0+(1-ab[prev]).sqrt()*eps
 return x.reshape(n,k,6)
@torch.inference_mode()
def post(arm,res,c):
 st=stats[arm];s=(c[:,None]+res*st['sd']).clamp_min(0);med=torch.quantile(s,.5,dim=1);r=s-med[:,None];r=torch.cat([r,torch.zeros_like(c[:,None])],dim=1);l,u=factors[arm];return (c[:,None]+torch.where(r<0,l*r,u*r)).clamp_min(0)
@torch.inference_mode()
def full(arm):
 x={k:v.cuda() if torch.is_tensor(v) else v for k,v in batch.items()};c,h=predict(x);return post(arm,sample(arm,h),c).cpu()
checks={'TFT_center_max_delta':delta,'TFT_hidden_max_delta':hdelta}
residuals={a:sample(a,hidden) for a in models}
for arm in models:
 s=post(arm,residuals[arm],center);assert torch.isfinite(s).all() and torch.allclose(torch.median(s,dim=1).values,center,atol=1e-5)
functions={'TFT_gpu':lambda:predict(gpu_batch)}
for arm in models:
 functions[arm+'/generator_gpu']=lambda a=arm:sample(a,hidden)
 functions[arm+'/postprocess_gpu']=lambda a=arm:post(a,residuals[a],center)
 functions[arm+'/full_cpu_to_cpu']=lambda a=arm:full(a)
for fn in functions.values():
 for _ in range(10):fn()
torch.cuda.synchronize();timings={k:[] for k in functions};keys=list(functions)
for rep in range(50):
 order=keys[rep%len(keys):]+keys[:rep%len(keys)]
 for key in order:
  torch.cuda.synchronize();start=time.perf_counter();value=functions[key]();torch.cuda.synchronize();timings[key].append((time.perf_counter()-start)*1000)
results={}
for key,values in timings.items():
 torch.cuda.synchronize();base=torch.cuda.memory_allocated();torch.cuda.reset_peak_memory_stats();functions[key]();torch.cuda.synchronize();a=np.array(values);results[key]={'median_ms':float(np.median(a)),'p95_ms':float(np.percentile(a,95)),'mean_ms':float(a.mean()),'std_ms':float(a.std(ddof=1)),'incremental_peak_MiB':(torch.cuda.max_memory_allocated()-base)/1024**2}
report={'protocol':{'GPU':torch.cuda.get_device_name(0),'torch':torch.__version__,'batch':32,'history':48,'horizon':6,'stochastic_trajectories':128,'final_members':129,'DDIM_steps':20,'warmups':10,'repeats':50,'precision':'float32 eager; no compile, no AMP','timing':'synchronized wall-clock; rotated stage order','TFT_stage':'GPU resident batch; includes output feature hook','generator_stage':'precomputed GPU TFT features; includes normalization and random noise','postprocess':'physical conversion, clip, median centering, asym calibration, append center','full_stage':'CPU prepared tensors to GPU, TFT, sampling, postprocess, result back to CPU; excludes data loading, model loading and raw preprocessing','checkpoint_seed':42,'memory_note':'increment above resident models and cached tensors; allocator/runtime process memory excluded'},'checks':checks,'results':results,'raw_timings_ms':timings}
(root/'results.json').write_text(json.dumps(report,indent=2));print(json.dumps({'checks':checks,'results':results}),flush=True)
