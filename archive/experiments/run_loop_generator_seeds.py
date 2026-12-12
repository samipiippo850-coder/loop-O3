import os,subprocess,json
from pathlib import Path
root=Path('runs/generator_loop_multiseed');root.mkdir(exist_ok=True)
protocol={'seeds':[42,43,44,45],'new_seeds':[43,44,45],'arms':['shared_loop2','independent2'],'TFT':'same fixed loop56 seed42','varied':'generator RNG only','selection':'per-run validation CRPS','calibration':False,'pair_initialization':'independent second block copies first; identical initial functions and random state within each seed','budget':'same max12000 and stopping policy','limitations':'historical test inspected; not predictor-seed robustness'}
(root/'protocol.json').write_text(json.dumps(protocol,indent=2))
for seed in [43,44,45]:
 out=f'runs/generator_loop_ablation{seed}'
 for mode in protocol['arms']:
  if Path(out,mode,'metrics.json').exists():continue
  source=Path(f'runs/generator_loop_ablation42/train_{mode}.py').read_text().replace('runs/generator_loop_ablation42',out).replace('torch.manual_seed(42);np.random.seed(42);random.seed(42)',f'torch.manual_seed({seed});np.random.seed({seed});random.seed({seed})').replace("'seed':42",f"'seed':{seed}")
  script=root/f'train_{seed}_{mode}.py';script.write_text(source)
  with (root/f'{seed}_{mode}.log').open('a') as log:
   p=subprocess.run(['teacher-env/bin/python','-u',str(script)],stdout=log,stderr=subprocess.STDOUT,env={**os.environ,'PYTHONPATH':str(Path.cwd())})
  if p.returncode:raise RuntimeError((seed,mode,p.returncode))
  print('DONE',seed,mode,flush=True)
print('ALL_DONE',flush=True)
