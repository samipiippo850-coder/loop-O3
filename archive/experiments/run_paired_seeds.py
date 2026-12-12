import os,subprocess,json
from pathlib import Path
root=Path('runs/paired_diffusion_multiseed');root.mkdir(exist_ok=True)
protocol={'seeds':[42,43,44],'predictor':'fixed SAME loop TFT56 checkpoint seed42 for all runs','varied':'diffusion initialization and optimization RNG only','generator':'direct paired residual v-prediction diffusion','calibration':'per seed fixed validation first-half factor; check latter half and test; no test selection','seed42':'runs/loop_diffusion_paired42','limitations':'not predictor-seed robustness; historical validation/test previously inspected'}
(root/'protocol.json').write_text(json.dumps(protocol,indent=2))
for seed in [43,44]:
 out=f'runs/loop_diffusion_paired{seed}'
 if Path(out,'metrics.json').exists():continue
 s=Path('loop_diffusion_paired.py').read_text().replace('runs/loop_diffusion_paired42',out).replace('torch.manual_seed(42);np.random.seed(42);random.seed(42)',f'torch.manual_seed({seed});np.random.seed({seed});random.seed({seed})').replace("'seed':42",f"'seed':{seed}")
 script=root/f'train{seed}.py';script.write_text(s)
 with (root/f'seed{seed}.log').open('a') as log:
  p=subprocess.run(['teacher-env/bin/python','-u',str(script)],stdout=log,stderr=subprocess.STDOUT,env={**os.environ,'PYTHONPATH':str(Path.cwd())})
 if p.returncode:raise RuntimeError((seed,p.returncode))
print('SEEDS_COMPLETE',flush=True)
