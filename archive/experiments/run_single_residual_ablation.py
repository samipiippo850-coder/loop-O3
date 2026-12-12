import os,json,subprocess
from pathlib import Path
r=Path('runs/generator_single_residual');r.mkdir(exist_ok=True)
for seed in [42,43,44,45]:
 out=r/f'seed{seed}'
 if (out/'metrics.json').exists():continue
 s=Path('runs/generator_loop_ablation42/train_shared_loop2.py').read_text().replace('runs/generator_loop_ablation42/shared_loop2',str(out)).replace('torch.manual_seed(42);np.random.seed(42);random.seed(42)',f'torch.manual_seed({seed});np.random.seed({seed});random.seed({seed})').replace("'seed':42",f"'seed':{seed}")
 s=s.replace('h=h+.5*F.silu(self.block(h));h=h+.5*F.silu(self.block(h))','h=h+.5*F.silu(self.block(h))').replace("'architecture':'shared_loop2'","'architecture':'single_residual'")
 p=r/f'train{seed}.py';p.write_text(s)
 with (r/f'seed{seed}.log').open('a') as log:
  v=subprocess.run(['teacher-env/bin/python','-u',str(p)],stdout=log,stderr=subprocess.STDOUT,env={**os.environ,'PYTHONPATH':str(Path.cwd())})
 if v.returncode:raise RuntimeError((seed,v.returncode))
 print('DONE',seed,flush=True)
