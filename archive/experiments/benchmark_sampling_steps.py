from pathlib import Path
s=Path('benchmark_generators_gpu.py').read_text().split("checks={'TFT_center_max_delta'")[0]
s=s.replace('range(100,0,-5)','range(100,0,-(100//SAMPLING_STEPS))').replace('prev=max(t-5,0)','prev=max(t-(100//SAMPLING_STEPS),0)')
SAMPLING_STEPS=20
exec(s)
from train_ozone import metrics
root=Path('runs/sampling_step_ablation');root.mkdir(exist_ok=True);quality=[];timing={}
# Use cached test TFT outputs for identical full-dataset quality inputs; online GPU TFT for latency.
allcenter=torch.tensor(cache['teacher_quantiles'][:,:,0],device='cuda');allhidden=torch.tensor(cache['teacher_hidden'],device='cuda');truth=cache['truth']
for seed in [42,43,44,45]:
 for arm in models:
  models[arm].load_state_dict(torch.load(f'runs/generator_loop_ablation{seed}/{arm}/denoiser.pt',map_location='cuda',weights_only=True));row=next(r for r in cal['runs'] if r['seed']==seed and r['arm']==arm);factors[arm]=(row['lower_factor'],row['upper_factor'])
  for steps in [20,10,5]:
   SAMPLING_STEPS=steps;torch.manual_seed(789);arr=[];raw=[]
   with torch.inference_mode():
    for i in range(0,len(allcenter),64):
     c=allcenter[i:i+64];h=allhidden[i:i+64];res=sample(arm,h);arr.append(post(arm,res,c).cpu().numpy());raw.append((c[:,None]+res*stats[arm]['sd']).clamp_min(0).cpu().numpy())
   ss=np.concatenate(arr);rr=np.concatenate(raw);m=metrics(ss,truth);lo,hi=np.quantile(ss,[.05,.95],axis=1);m['interval_score90']=float((hi-lo+20*np.maximum(lo-truth,0)+20*np.maximum(truth-hi,0)).mean());quality.append({'seed':seed,'arm':arm,'steps':steps,'final':m,'raw':metrics(rr,truth)});print('QUALITY',seed,arm,steps,m['CRPS'],m['coverage90'],flush=True)
# Restore seed42 for fixed-weight timing.
for arm in models:
 models[arm].load_state_dict(torch.load(f'runs/generator_loop_ablation42/{arm}/denoiser.pt',map_location='cuda',weights_only=True));row=next(r for r in cal['runs'] if r['seed']==42 and r['arm']==arm);factors[arm]=(row['lower_factor'],row['upper_factor'])
keys=[(a,k) for a in models for k in [20,10,5]];times={str(k):[] for k in keys}
for arm,steps in keys:
 SAMPLING_STEPS=steps
 for _ in range(10):full(arm)
torch.cuda.synchronize()
for rep in range(50):
 for arm,steps in keys[rep%len(keys):]+keys[:rep%len(keys)]:
  SAMPLING_STEPS=steps;torch.cuda.synchronize();t=time.perf_counter();full(arm);torch.cuda.synchronize();times[str((arm,steps))].append((time.perf_counter()-t)*1000)
for arm,steps in keys:
 v=np.array(times[str((arm,steps))]);timing.setdefault(arm,{})[steps]={'median_ms':float(np.median(v)),'p95_ms':float(np.percentile(v,95)),'std_ms':float(v.std(ddof=1))}
agg={}
for arm in models:
 agg[arm]={}
 for steps in [20,10,5]:
  rows=[r for r in quality if r['arm']==arm and r['steps']==steps];agg[arm][steps]={k:{'mean':float(np.mean([r['final'][k] for r in rows])),'std':float(np.std([r['final'][k] for r in rows],ddof=1))} for k in ['MAE','CRPS','coverage90','width90','interval_score90']}
report={'protocol':'same models, data, batch32,128 random paths plus center129 final members; steps20/10/5 only; eta0; calibration factors fixed from20-step validation; no retraining or recalibration; quality4 seeds, latencyseed42; warm10 repeat50 rotate,synchronize, CPU-input to CPU-output inclTFT/postprocessing; FP32 eager; historical exploratory','quality_runs':quality,'aggregate':agg,'timing':timing,'raw_timings':times}
(root/'summary.json').write_text(json.dumps(report,indent=2))
for arm in models:
 for steps in [20,10,5]:print('RESULT',arm,steps,'latency',timing[arm][steps],{k:round(agg[arm][steps][k]['mean'],5) for k in ['MAE','CRPS','coverage90','width90','interval_score90']},flush=True)
