import os,subprocess
from pathlib import Path
root=Path('runs/generator_full_ablation');root.mkdir(exist_ok=True)
for seed in [43,44,45]:
 out=Path(f'runs/generator_loop_ablation{seed}')/'baseline'
 if (out/'metrics.json').exists():continue
 s=Path('runs/generator_loop_ablation42/train_baseline.py').read_text().replace('runs/generator_loop_ablation42',f'runs/generator_loop_ablation{seed}').replace('torch.manual_seed(42);np.random.seed(42);random.seed(42)',f'torch.manual_seed({seed});np.random.seed({seed});random.seed({seed})').replace("'seed':42",f"'seed':{seed}")
 p=root/f'train_baseline{seed}.py';p.write_text(s)
 with (root/f'baseline{seed}.log').open('a') as log:
  v=subprocess.run(['teacher-env/bin/python','-u',str(p)],stdout=log,stderr=subprocess.STDOUT,env={**os.environ,'PYTHONPATH':str(Path.cwd())})
 if v.returncode:raise RuntimeError((seed,v.returncode))
 print('DONE',seed,flush=True)
