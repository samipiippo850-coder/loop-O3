import json,time,math,random
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors
from forecast_repo_transfer import PredictiveDriftStudent
from train_ozone import metrics
from distill_drift import energy_score

torch.set_num_threads(4)
torch.manual_seed(42);np.random.seed(42);random.seed(42)
out=Path('runs/generator_loop_ablation42/independent2');out.mkdir(exist_ok=True)
d={s:dict(np.load('runs/tft_width56_shared/width56/'+s+'_teacher_targets.npz')) for s in ['train','val','test']}
mu=float(d['train']['truth'].mean());sd=float(d['train']['truth'].std());centers={};contexts={}
for split,v in d.items():
 centers[split]=torch.tensor((v['teacher_quantiles'][:,:,0]-mu)/sd,device='cuda');contexts[split]=torch.tensor(v['teacher_hidden'],device='cuda')
cm=contexts['train'].mean((0,1));cs=contexts['train'].std((0,1)).clamp_min(.1)
contexts={s:(v-cm)/cs for s,v in contexts.items()}
ty=torch.tensor((d['train']['truth']-mu)/sd,device='cuda');residual=ty-centers['train']
class Denoiser(nn.Module):
 def __init__(self):
  super().__init__();self.input=nn.Linear(6+336+16,128);self.block=nn.Linear(128,128);self.output=nn.Linear(128,6)
  self.block2=__import__("copy").deepcopy(self.block)
 def forward(self,x,t,c):
  freq=torch.exp(torch.linspace(0,math.log(1000),8,device=x.device));a=t[:,None]*freq[None]
  h=F.silu(self.input(torch.cat([x,c.flatten(1),a.sin(),a.cos()],1)))
  h=h+.5*F.silu(self.block(h));h=h+.5*F.silu(self.block2(h))
  return self.output(h)
model=Denoiser().cuda();opt=torch.optim.AdamW(model.parameters(),lr=.0002,weight_decay=.0001)
# Cosine cumulative alpha; train epsilon prediction, sample deterministic DDIM with random initial noise.
u=torch.linspace(0,1,101,device='cuda');ab=torch.cos((u+.008)/1.008*math.pi/2).square();ab=(ab/ab[0]).clamp_min(1e-5)
def sample(split,k=64):
 arr=[];model.eval()
 with torch.no_grad():
  for start in range(0,len(contexts[split]),64):
   c=contexts[split][start:start+64];n=len(c);c=c[:,None].expand(-1,k,-1,-1).reshape(n*k,6,56)
   x=torch.randn(n*k,6,device='cuda');times=list(range(100,0,-5))
   for t in times:
    prev=max(t-5,0);eps=model(x,torch.full((len(x),),t/100,device='cuda'),c)
    v=eps; x0=ab[t].sqrt()*x-(1-ab[t]).sqrt()*v; eps=(1-ab[t]).sqrt()*x+ab[t].sqrt()*v; x=ab[prev].sqrt()*x0+(1-ab[prev]).sqrt()*eps
   arr.append((centers[split][start:start+n,None]+x.reshape(n,k,6)).cpu().numpy())
 return (np.concatenate(arr)*sd+mu).clip(0)
protocol={'architecture':'independent2','seed':42,'basis_frozen':True,'target':'direct paired true residual for each historical condition; no neighbour bank','teacher_losses':False,'parameterization':'v prediction; avoids division by near-zero alpha at sampling','diffusion_steps':100,'DDIM_steps':20,'eta':0,'selection':'validation CRPS only','max_steps':12000,'min_steps':4000,'patience_checks':4,'eval_every':1000,'validation_samples':64,'final_samples':128,'limitations':['single seed screening','historical test already inspected','in-sample paired residuals; chronological out-of-fold residuals NOT yet constructed','objectives and parameter counts differ; not equal compute benchmark']}
(out/'protocol.json').write_text(json.dumps(protocol,indent=2));best=float('inf');stale=0;history=[];beg=time.time()
for step in range(1,12001):
 model.train();idx=torch.randint(len(ty),(128,),device='cuda');j=torch.randint(16,(128,),device='cuda');x0=residual[idx]
 t=torch.randint(1,101,(128,),device='cuda');eps=torch.randn_like(x0);a=ab[t,None]
 pred=model(a.sqrt()*x0+(1-a).sqrt()*eps,t/100,contexts['train'][idx]);loss=F.mse_loss(pred,a.sqrt()*eps-(1-a).sqrt()*x0)
 assert torch.isfinite(loss);opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1);opt.step()
 if step%1000==0:
  with torch.random.fork_rng(devices=[0]):
   torch.manual_seed(123);v=metrics(sample('val'),d['val']['truth'])
  row={'step':step,'loss':float(loss.detach()),**v};history.append(row);print('PROGRESS',json.dumps(row),flush=True)
  if v['CRPS']<best-.001:
   best=v['CRPS'];beststep=step;stale=0;torch.save(model.state_dict(),out/'denoiser.pt')
  else:stale+=1
  (out/'training.json').write_text(json.dumps(history,indent=2))
  if step>=4000 and stale>=4:break
model.load_state_dict(torch.load(out/'denoiser.pt',weights_only=True));scores={}
for split in ['val','test']:
 with torch.random.fork_rng(devices=[0]):
  torch.manual_seed(789);ss=sample(split,128)
 scores[split]=metrics(ss,d[split]['truth']);scores[split]['energy_score']=float(energy_score(torch.tensor(ss),torch.tensor(d[split]['truth'])))
 np.savez_compressed(out/(split+'_samples.npz'),samples=ss,truth=d[split]['truth'])
result={'steps_run':step,'best_step':beststep,'stale_checks':stale,'reached_cap':step==12000,'seconds':time.time()-beg,'parameters':sum(p.numel() for p in model.parameters()),'scores':scores}
(out/'metrics.json').write_text(json.dumps(result,indent=2));torch.save({'state_dict':model.state_dict(),'context_mean':cm.cpu(),'context_std':cs.cpu(),'alpha_bar':ab.cpu(),'basis_checkpoint':'runs/tft_width56_shared/width56/checkpoints/teacher-best.ckpt','mu':mu,'sd':sd},out/'pipeline_metadata.pt')
print('COMPLETED',json.dumps(result),flush=True)
