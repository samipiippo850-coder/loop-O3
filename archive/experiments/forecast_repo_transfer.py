"""Prediction-branch pretraining for Drifting, inspired by TimeDitilling---CNN.
Student noise branch is deliberately not trained at this stage.
"""
import argparse,json,random,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from train_teacher import error

SOURCE='https://github.com/samipiippo850-coder/TimeDitilling---CNN'
COMMIT='59736a3f300d72974b89728dc4ec9ab9153ff11d'


class PredictiveDriftStudent(nn.Module):
    def __init__(self,kind,mean_o3,std_o3,target_mu,target_sd):
        super().__init__();self.kind=kind
        self.register_buffer('scales',torch.tensor([mean_o3,std_o3,target_mu,target_sd]))
        if kind=='cnn':
            self.embed=nn.Linear(6,34)
            self.core=nn.Sequential(nn.Conv1d(34,34,5,padding=2),nn.GELU(),
                                    nn.Conv1d(34,34,5,padding=2),nn.GELU())
            self.channel_readout=nn.Linear(8*34,16)
            dim=30*16+30+24
        else:dim=48*30+30+24
        self.fusion=nn.Sequential(nn.Linear(dim,96),nn.GELU(),nn.Linear(96,6*48))
        self.center_head=nn.Linear(48,1)
        self.noise_head=nn.Sequential(nn.Linear(56,48),nn.SiLU(),nn.Linear(48,1))
        # This branch is a future interface, not a trained probabilistic predictor.
        for p in self.noise_head.parameters():p.requires_grad_(False)
        nn.init.zeros_(self.noise_head[-1].weight);nn.init.zeros_(self.noise_head[-1].bias)

    def forward(self,x):
        hist=x[:,:1440].reshape(-1,48,30)
        mean=hist.mean(1,keepdim=True).detach();centered=hist-mean
        if self.kind=='cnn':
            # Shared temporal convolution across variables, then cross-variable fusion.
            a=centered.transpose(1,2).reshape(-1,8,6)
            z=self.embed(a)
            z=z+self.core(z.transpose(1,2)).transpose(1,2)
            encoded=self.channel_readout(z.flatten(1)).reshape(len(x),-1)
        else:encoded=centered.flatten(1)
        feature=self.fusion(torch.cat([encoded,mean[:,0],x[:,-24:]],-1)).reshape(-1,6,48)
        mean_o3,std_o3,mu,sd=self.scales
        baseline=(mean[:,0,0]*std_o3+mean_o3-mu)/sd
        pred=self.center_head(feature).squeeze(-1)+baseline[:,None]
        return pred,feature


def multiscale_mse(a,b):
    losses=[]
    while True:
        losses.append((a-b).square().mean())
        if a.shape[1]<2:break
        a=F.avg_pool1d(a.transpose(1,2),2).transpose(1,2)
        b=F.avg_pool1d(b.transpose(1,2),2).transpose(1,2)
    return torch.stack(losses).mean()


def magnitude_kl(a,b):
    # Temporal amplitude only: no explicit phase supervision.
    sa=torch.fft.rfft(a,dim=1).abs()[:,1:]/.5
    sb=torch.fft.rfft(b,dim=1).abs()[:,1:]/.5
    return F.kl_div(F.log_softmax(sa,dim=1),F.softmax(sb,dim=1),reduction='mean')


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--teacher-root',default='runs/teacher_extended42')
    ap.add_argument('--out',default='runs/forecast_repo_v1')
    args=ap.parse_args()
    root=Path(args.out);root.mkdir(parents=True,exist_ok=True)
    teacherroot=Path(args.teacher_root)
    assert (teacherroot/'continuation.json').exists(),'Teacher continuation not finished'
    d={s:dict(np.load(teacherroot/(s+'_teacher_targets.npz'))) for s in ['train','val','test']}
    meta=json.loads((teacherroot/'protocol.json').read_text())
    mu=float(d['train']['truth'].mean());sd=float(d['train']['truth'].std())
    h=d['train']['teacher_hidden'];hm=h.mean((0,1));hs=h.std((0,1)).clip(.1)
    tx=torch.tensor(d['train']['x'],device='cuda')
    ty=torch.tensor((d['train']['truth']-mu)/sd,device='cuda')
    ti=int(np.argmin(abs(d['train']['quantile_levels']-.5)))
    tp=torch.tensor((d['train']['teacher_quantiles'][:,:,ti]-mu)/sd,device='cuda')
    th=torch.tensor((h-hm)/hs,device='cuda')
    modes={'mlp_no_kd':('mlp','none'),'cnn_no_kd':('cnn','none'),
           'cnn_point_hidden_kd':('cnn','point'),'cnn_multiscale_fft_kd':('cnn','repo')}
    torch.set_num_threads(4)
    config={'source':SOURCE,'commit':COMMIT,'modes':modes,'seeds':[42,43,44],
        'stage':'Drifting prediction branch pretraining; NO noise-branch training',
        'context':48,'horizon':6,'max_epochs':240,'min_epochs':50,'early_stop_patience':25,
        'lr':.0003,'lr_plateau_patience':6,'lr_min':1e-6,'batch':128,
        'selection':'validation MSE; no test evaluation during optimization',
        'teacher':str(teacherroot),'noise_branch_trained':False,
        'distillation_weights':{'output':.5,'feature':.1},
        'adaptations':['720->720 becomes 48->6','patch length 6, 8 historical patches',
            'shared variable CNN plus cross-variable fusion for O3 target',
            'feature loss aligned to 6 forecast-time tokens of width 48',
            'pooling stops before empty output: temporal lengths 6,3,1',
            'FFT along real forecast time axis, not arbitrary latent-coordinate order'],
        'limitations':['short 6h horizon has only three non-DC FFT bins',
            'single station and one teacher seed','historical test already inspected',
            'not evidence for generating new synthetic data','not exact repository reproduction']}
    (root/'protocol.json').write_text(json.dumps(config,indent=2))
    # Sanity checks on short-horizon losses and finite gradients.
    q=torch.randn(4,6,48,device='cuda',requires_grad=True)
    assert multiscale_mse(q,q).item()==0
    loss=multiscale_mse(q,torch.zeros_like(q))+magnitude_kl(q,torch.randn_like(q))
    loss.backward();assert torch.isfinite(q.grad).all()
    allrows=[];start_all=time.time()
    for seed in config['seeds']:
        for mode,(kind,kd) in modes.items():
            out=root/f'{seed}_{mode}';out.mkdir(exist_ok=True)
            if (out/'metrics.json').exists():
                allrows.append(json.loads((out/'metrics.json').read_text()));continue
            torch.manual_seed(seed);np.random.seed(seed);random.seed(seed)
            model=PredictiveDriftStudent(kind,meta['means']['O3'],meta['std']['O3'],mu,sd).cuda()
            opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=.0003,weight_decay=.0001)
            sched=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,patience=6,factor=.5,min_lr=1e-6)
            def predict(split):
                model.eval()
                with torch.no_grad():
                    pp=np.concatenate([model(torch.tensor(xx,device='cuda'))[0].cpu().numpy()
                                       for xx in np.array_split(d[split]['x'],max(1,len(d[split]['x'])//128))])
                return (pp*sd+mu).clip(0)
            history=[];best=float('inf');bestepoch=0;stale=0;beg=time.time()
            for epoch in range(240):
                model.train();perm=torch.randperm(len(tx),device='cuda');tot=0;totgt=0
                for idx in perm.split(128):
                    pred,feat=model(tx[idx]);gt=(pred-ty[idx]).square().mean();loss=gt
                    if kd=='point':
                        loss=loss+.5*(pred-tp[idx]).square().mean()+.1*(feat-th[idx]).square().mean()
                    elif kd=='repo':
                        loss=loss+.5*(multiscale_mse(pred[:,:,None],tp[idx,:,None])+
                            magnitude_kl(pred[:,:,None],tp[idx,:,None]))
                        loss=loss+.1*(multiscale_mse(feat,th[idx])+magnitude_kl(feat,th[idx]))
                    assert torch.isfinite(loss)
                    opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1);opt.step()
                    tot+=float(loss.detach())*len(idx);totgt+=float(gt.detach())*len(idx)
                pv=predict('val');vmse=float(((pv-d['val']['truth'])**2).mean())
                valmae=float(abs(pv-d['val']['truth']).mean())
                row={'epoch':epoch+1,'train_loss':tot/len(tx),'train_true_mse_normalized':totgt/len(tx),
                     'val_MSE':vmse,'val_MAE':valmae,'lr':opt.param_groups[0]['lr']}
                history.append(row);sched.step(vmse)
                if vmse<best-.001:
                    best=vmse;bestepoch=epoch+1;stale=0
                    torch.save({'state_dict':model.state_dict(),'kind':kind,'mu':mu,'sd':sd,
                        'mean_o3':meta['means']['O3'],'std_o3':meta['std']['O3'],
                        'noise_branch_trained':False},out/'prediction_branch.pt')
                else:stale+=1
                if (epoch+1)%20==0:
                    print('PROGRESS '+json.dumps({'seed':seed,'mode':mode,**row,'best_epoch':bestepoch}),flush=True)
                if epoch+1>=50 and stale>=25:break
            ck=torch.load(out/'prediction_branch.pt',weights_only=True)
            model.load_state_dict(ck['state_dict'])
            scores={};preds={}
            for split in ['train','val','test']:
                pp=predict(split);preds[split]=pp;scores[split]=error(pp,d[split]['truth'])
            last=history[-1]
            result={'seed':seed,'mode':mode,'kind':kind,'epochs_run':len(history),'best_epoch':bestepoch,
                'last_lr':last['lr'],'stale_epochs':stale,'reached_cap':len(history)==240,
                'stopped_by_patience':len(history)<240,'best_validation_MSE':best,
                'best_in_last_20_epochs':bestepoch>len(history)-20,
                'parameters_trainable':sum(p.numel() for p in model.parameters() if p.requires_grad),
                'seconds':time.time()-beg,'noise_branch_trained':False,'scores':scores}
            np.savez_compressed(out/'predictions.npz',**preds)
            (out/'training.json').write_text(json.dumps(history,indent=2))
            (out/'metrics.json').write_text(json.dumps(result,indent=2))
            allrows.append(result);print('COMPLETED '+json.dumps(result),flush=True)
    summary={'protocol':config,'runs':allrows,'aggregate':{},'elapsed_seconds':time.time()-start_all,
             'teacher_continuation':json.loads((teacherroot/'continuation.json').read_text())}
    for mode in modes:
        rows=[r for r in allrows if r['mode']==mode];summary['aggregate'][mode]={}
        for split in ['val','test']:
            summary['aggregate'][mode][split]={}
            for key in ['MAE','RMSE']:
                v=np.array([r['scores'][split][key] for r in rows])
                summary['aggregate'][mode][split][key]={'mean':float(v.mean()),'std':float(v.std(ddof=1))}
    for split in ['val','test']:
        med=d[split]['teacher_quantiles'][:,:,ti];summary['teacher_'+split]=error(med,d[split]['truth'])
    summary['validation_best_mode']=min(modes,key=lambda m:summary['aggregate'][m]['val']['RMSE']['mean'])
    summary['convergence_flags']=[{'seed':r['seed'],'mode':r['mode'],'reached_cap':r['reached_cap'],
        'best_in_last_20':r['best_in_last_20_epochs']} for r in allrows if r['reached_cap'] or r['best_in_last_20_epochs']]
    (root/'summary.json').write_text(json.dumps(summary,indent=2))
    print('FINAL '+json.dumps({'aggregate':summary['aggregate'],'teacher_test':summary['teacher_test'],
         'validation_best_mode':summary['validation_best_mode'],'convergence_flags':summary['convergence_flags']}),flush=True)


if __name__=='__main__':main()
