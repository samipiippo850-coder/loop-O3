import os,json,subprocess
from pathlib import Path
r=Path('runs/tft_mid_controls_v1');r.mkdir(exist_ok=True);rows=[]
source=Path('train_teacher_large_mae.py').read_text()
for w in [64,80]:
 out=r/f'width{w}'
 if not (out/'metrics.json').exists():
  s=source.replace('hidden_size=96',f'hidden_size={w}').replace('hidden_continuous_size=24',f'hidden_continuous_size={w//4}')
  p=r/f'train{w}.py';p.write_text(s)
  with (r/f'width{w}.log').open('a') as log:
   v=subprocess.run(['teacher-env/bin/python','-u',str(p),'--epochs','100','--out',str(out)],stdout=log,stderr=subprocess.STDOUT,env={**os.environ,'PYTHONPATH':str(Path.cwd())})
  if v.returncode:raise RuntimeError(w)
 m=json.loads((out/'metrics.json').read_text());rows.append({'width':w,'parameters':m['teacher_parameters'],'val_MAE':m['splits']['val']['teacher']['MAE'],'test_MAE':m['splits']['test']['teacher']['MAE']});(r/'progress.json').write_text(json.dumps(rows,indent=2))
(r/'summary.json').write_text(json.dumps(rows,indent=2))
