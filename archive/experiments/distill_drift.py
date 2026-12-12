"""Train TFT-distilled conditional Drifting student; teacher only used in training.
Not an implementation of the original TimeDistill algorithm.
"""
import argparse,json,time,random
from pathlib import Path
import numpy as np
import torch
from torch import nn
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors
from train_ozone import drift_loss,metrics


class DriftStudent(nn.Module):
    def __init__(self,d,rep_dim):
        super().__init__()
        self.encoder=nn.Sequential(nn.Linear(d,64),nn.SiLU(),nn.Linear(64,64),nn.SiLU())
        self.generator=nn.Sequential(nn.Linear(72,64),nn.SiLU(),nn.Linear(64,6))
        self.feature_head=nn.Linear(64,rep_dim)
    def forward(self,x,k=32):
        h=self.encoder(x)
        z=torch.randn(len(x),k,8,device=x.device)
        y=self.generator(torch.cat([h[:,None].expand(-1,k,-1),z],-1))
        return y,self.feature_head(h)


def energy_score(samples,y):
    k=samples.shape[1]
    attraction=torch.linalg.vector_norm(samples-y[:,None],dim=-1).mean()
    repulsion=torch.cdist(samples,samples).sum()/(len(samples)*k*(k-1))
    return attraction-.5*repulsion


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--steps',type=int,default=4000)
    ap.add_argument('--seed',type=int,default=42);ap.add_argument('--out',default='runs/distill42')
    a=ap.parse_args();out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(4);random.seed(a.seed);np.random.seed(a.seed)
    data={s:dict(np.load('runs/teacher42/'+s+'_teacher_targets.npz')) for s in ['train','val','test']}
    train=data['train'];mu=float(train['truth'].mean());sd=float(train['truth'].std())
    hmean=train['teacher_hidden'].reshape(len(train['x']),-1).mean(0)
    hstd=train['teacher_hidden'].reshape(len(train['x']),-1).std(0).clip(.1)
    pca=PCA(n_components=24,random_state=a.seed,svd_solver='randomized').fit(train['x'])
    features=pca.transform(train['x']);ps=features.std(0).clip(.1);features/=ps
    bank=NearestNeighbors(n_neighbors=16).fit(features).kneighbors(features,return_distance=False)
    tx=torch.tensor(train['x'],device='cuda');ty=torch.tensor((train['truth']-mu)/sd,device='cuda')
    pos=ty[torch.tensor(bank,device='cuda')]
    hidden=torch.tensor((train['teacher_hidden'].reshape(len(tx),-1)-hmean)/hstd,device='cuda')
    levels=torch.tensor([.1,.25,.5,.75,.9],device='cuda')
    teacher_levels=train['quantile_levels']
    indices=[int(np.argmin(abs(teacher_levels-q))) for q in [.1,.25,.5,.75,.9]]
    tq=torch.tensor((train['teacher_quantiles'][:,:,indices]-mu)/sd,device='cuda')
    def draws(model,split,k=64):
        xx=torch.tensor(data[split]['x'],device='cuda')
        with torch.no_grad():
            result=np.concatenate([model(c,k)[0].cpu().numpy() for c in xx.split(128)])
        return (result*sd+mu).clip(0)
    histories={};selected={};timings={}
    for mode in ['no_distillation','tft_distillation']:
        # Same architecture, initialization, minibatch order and training RNG.
        torch.manual_seed(a.seed);rng=np.random.default_rng(a.seed)
        model=DriftStudent(tx.shape[1],hidden.shape[1]).cuda()
        opt=torch.optim.AdamW(model.parameters(),lr=2e-4,weight_decay=1e-4)
        best=float('inf');history=[];start=time.time()
        for step in range(a.steps):
            idx=rng.integers(len(tx),size=64)
            generated,representation=model(tx[idx],32)
            ld=drift_loss(generated,pos[idx]);es=energy_score(generated,ty[idx])
            # Proper joint-score supervision is identical in both arms.
            loss=ld+.2*es
            lq=torch.zeros((),device='cuda');lh=torch.zeros_like(lq)
            if mode=='tft_distillation':
                student_q=torch.quantile(generated,levels,dim=1).permute(1,2,0)
                lq=(student_q-tq[idx]).abs().mean()
                lh=(representation-hidden[idx]).square().mean()
                loss=loss+.5*lq+.1*lh
            if not torch.isfinite(loss):raise RuntimeError('Nonfinite loss')
            opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1);opt.step()
            if (step+1)%400==0 or step+1==a.steps:
                with torch.random.fork_rng(devices=[0]):
                    torch.manual_seed(123);v=metrics(draws(model,'val',64),data['val']['truth'])
                row={'step':step+1,'drift_loss':float(ld),'energy':float(es),
                     'quantile_kd':float(lq),'hidden_kd':float(lh),**v}
                history.append(row);print(mode,json.dumps(row),flush=True)
                if v['CRPS']<best:
                    best=v['CRPS'];selected[mode]=step+1
                    torch.save(model.state_dict(),out/(mode+'.pt'))
        timings[mode]=time.time()-start;histories[mode]=history
    result={'config':vars(a),'teacher':'runs/teacher42/checkpoints/teacher-best.ckpt',
        'mu':mu,'sd':sd,'selected_steps':selected,'training_seconds':timings,
        'loss_weights':{'drift':1,'energy':.2,'quantile_kd':.5,'hidden_kd':.1},
        'teacher_at_inference':False,'teacher_hidden_dimension':hidden.shape[1],
        'protocol':'identical architecture, initial seed, batch order, neighbour bank and eval RNG',
        'splits':{},'limitations':['one seed, one station','approximate conditional neighbour bank',
        'teacher in-sample targets; no cross-fitting','not original TimeDistill',
        'no O3ResNet teacher yet','marginal CRPS does not fully assess trajectory dependence']}
    def joint_score(samples,y):
        s=torch.tensor(samples);t=torch.tensor(y)
        return float(energy_score(s,t))
    for split in ['val','test']:
        result['splits'][split]={}
        for mode in ['no_distillation','tft_distillation']:
            model=DriftStudent(tx.shape[1],hidden.shape[1]).cuda()
            model.load_state_dict(torch.load(out/(mode+'.pt'),weights_only=True));model.eval()
            torch.manual_seed(789)
            samples=draws(model,split,128)
            score=metrics(samples,data[split]['truth'])
            score['energy_score']=joint_score(samples,data[split]['truth'])
            diff=np.diff(samples,axis=-1);true_diff=np.diff(data[split]['truth'],axis=-1)
            score['mean_absolute_hourly_change']=float(abs(diff).mean())
            score['truth_mean_absolute_hourly_change']=float(abs(true_diff).mean())
            result['splits'][split][mode]=score
            np.savez_compressed(out/(split+'_'+mode+'.npz'),truth=data[split]['truth'],samples=samples)
    quant=data['test']['teacher_quantiles'];ql=data['test']['quantile_levels']
    result['teacher_test_MAE']=float(abs(quant[:,:,np.argmin(abs(ql-.5))]-data['test']['truth']).mean())
    # Verify deployment does not require teacher outputs or representation head.
    model=DriftStudent(tx.shape[1],hidden.shape[1]).cuda()
    model.load_state_dict(torch.load(out/'tft_distillation.pt',weights_only=True));model.eval()
    deployed=nn.ModuleDict({'encoder':model.encoder,'generator':model.generator})
    torch.save({'state_dict':deployed.state_dict(),'input_dim':tx.shape[1],'mu':mu,'sd':sd},out/'student_deploy.pt')
    torch.manual_seed(10)
    expected=model(tx[:4],8)[0]
    torch.manual_seed(10)
    hh=deployed['encoder'](tx[:4]);zz=torch.randn(4,8,8,device='cuda')
    actual=deployed['generator'](torch.cat([hh[:,None].expand(-1,8,-1),zz],-1))
    assert torch.equal(expected,actual)
    result['teacher_free_deployment_check']=True
    result['deployment_parameters']=sum(p.numel() for p in deployed.parameters())
    (out/'metrics.json').write_text(json.dumps(result,indent=2))
    (out/'training.json').write_text(json.dumps(histories,indent=2))
    print('FINAL '+json.dumps(result),flush=True)


if __name__=='__main__':main()
