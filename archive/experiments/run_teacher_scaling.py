import json,subprocess,time,hashlib
from pathlib import Path
root=Path('runs/teacher_scaling_v1');root.mkdir(exist_ok=True)
protocol={'widths':[48,96,128,192,256],'seed':42,'lstm_layers':2,'attention_heads':4,'continuous_width':'hidden_width / 4','objective':'MAE via QuantileLoss([0.5])','learning_rate':.0003,'max_epochs':100,'min_epochs':25,'early_stop_patience':12,'selection':'validation MAE only; test not used for capacity choice','saturation_rule':'two consecutive added widths improve running-best validation MAE by less than 0.3%; exploratory heuristic','limits':'width256 hard budget cap; single seed; no proof of global optimum','baseline96':'runs/teacher_large_mae42'}
(root/'protocol.json').write_text(json.dumps(protocol,indent=2));source=Path('train_teacher_large_mae.py').read_text();rows=[];best=float('inf');small=0
for width in protocol['widths']:
 out=Path('runs/teacher_large_mae42') if width==96 else root/f'width{width}'
 if not (out/'metrics.json').exists():
  script=root/f'train_width{width}.py';s=source.replace('hidden_size=96',f'hidden_size={width}').replace('hidden_continuous_size=24',f'hidden_continuous_size={width//4}')
  s=s.replace('save_top_k=1)', 'save_top_k=1,save_last=True)')
  s=s.replace("trainer.fit(teacher,loaders['train'],loaders['val'])","trainer.fit(teacher,loaders['train'],loaders['val'],ckpt_path=(str(out/'checkpoints'/'last.ckpt') if (out/'checkpoints'/'last.ckpt').exists() else (str(max((out/'checkpoints').glob('*.ckpt'),key=lambda p:p.stat().st_mtime)) if list((out/'checkpoints').glob('*.ckpt')) else None)),weights_only=False)")
  script.write_text(s)
  with (root/f'width{width}.log').open('a') as log:
   result=subprocess.run(['teacher-env/bin/python','-u',str(script),'--epochs','100','--out',str(out)],stdout=log,stderr=subprocess.STDOUT,env={**__import__('os').environ,'PYTHONPATH':str(Path.cwd())})
  if result.returncode:raise RuntimeError(f'width{width} failed; see log')
 m=json.loads((out/'metrics.json').read_text());val=m['splits']['val']['teacher']['MAE'];gain=(best-val)/best if best<float('inf') else None
 if gain is not None:small=small+1 if gain<.003 else 0
 best=min(best,val);row={'width':width,'continuous_width':width//4,'val_MAE':val,'gain_vs_previous_best':gain,'parameters':m['teacher_parameters'],'training_pipeline_seconds':m['elapsed_seconds'],'root':str(out)};rows.append(row);(root/'progress.json').write_text(json.dumps(rows,indent=2));print('CAPACITY_DONE',json.dumps(row),flush=True)
 if small>=2:break
selected=min(rows,key=lambda r:r['val_MAE']);(root/'summary.json').write_text(json.dumps({'protocol':protocol,'runs':rows,'selected':selected,'saturation_heuristic_met':small>=2},indent=2));print('DONE',json.dumps(selected),flush=True)
