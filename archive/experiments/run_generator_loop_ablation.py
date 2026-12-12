import os,json,subprocess
from pathlib import Path
r=Path('runs/generator_loop_ablation42');r.mkdir(exist_ok=True)
protocol={'seed':42,'arms':['baseline','shared_loop2','independent2'],'predictor':'fixed loop TFT56','data':'same direct paired residuals','noise':'same v-prediction100 steps, DDIM20','training':'same AdamW and validation CRPS stopping; max12000','calibration':False,'loop':'hidden h <- h + .5*SiLU(W h+b), twice','fairness':'B/C start as identical functions via copying block1 to block2; B and A have equal parameter counts, C adds one block; compute not matched across all arms','selection':'validation only; historical exploratory'}
(r/'protocol.json').write_text(json.dumps(protocol,indent=2))
source=Path('loop_diffusion_paired.py').read_text();a=source.index('class Denoiser');b=source.index('model=Denoiser()',a)
for mode in protocol['arms']:
 out=r/mode
 if (out/'metrics.json').exists():continue
 s=source.replace('runs/loop_diffusion_paired42',str(out))
 if mode!='baseline':
  cls='''class Denoiser(nn.Module):
 def __init__(self):
  super().__init__();self.input=nn.Linear(6+336+16,128);self.block=nn.Linear(128,128);self.output=nn.Linear(128,6)
  SECOND
 def forward(self,x,t,c):
  freq=torch.exp(torch.linspace(0,math.log(1000),8,device=x.device));a=t[:,None]*freq[None]
  h=F.silu(self.input(torch.cat([x,c.flatten(1),a.sin(),a.cos()],1)))
  h=h+.5*F.silu(self.block(h));h=h+.5*F.silu(BLOCK2(h))
  return self.output(h)
'''
  cls=cls.replace('SECOND','self.block2=__import__("copy").deepcopy(self.block)' if mode=='independent2' else 'pass').replace('BLOCK2','self.block2' if mode=='independent2' else 'self.block')
  aa=s.index('class Denoiser');bb=s.index('model=Denoiser()',aa);s=s[:aa]+cls+s[bb:]
 s=s.replace("'seed':42",f"'architecture':'{mode}','seed':42")
 script=r/f'train_{mode}.py';script.write_text(s)
 with (r/f'{mode}.log').open('a') as log:
  p=subprocess.run(['teacher-env/bin/python','-u',str(script)],stdout=log,stderr=subprocess.STDOUT,env={**os.environ,'PYTHONPATH':str(Path.cwd())})
 if p.returncode:raise RuntimeError((mode,p.returncode))
 print('DONE',mode,flush=True)
print('ALL_DONE',flush=True)
