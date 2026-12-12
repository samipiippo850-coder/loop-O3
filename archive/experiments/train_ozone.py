"""Conditional Drifting ozone reconstruction pilot; upstream lambertae/drifting MIT.

Conditional positives are training-only nearest neighbours, an approximate
conditional distribution, not an exact reproduction of ImageNet training.
"""
import argparse, hashlib, io, json, random, time, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
import torch.nn.functional as F
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def drift_loss(gen, pos):
    # PyTorch port of upstream drift_loss.py (unweighted, no fixed_neg).
    with torch.no_grad():
        old = gen.detach()
        targets = torch.cat([old, pos], 1)
        d = torch.cdist(old, targets).clamp_min(1e-4)
        scale = d.mean().clamp_min(1e-3)
        coord_scale = (scale / gen.shape[-1] ** .5).clamp_min(1e-3)
        x, t = old / coord_scale, targets / coord_scale
        d = d / scale
        n = gen.shape[1]
        d[:, torch.arange(n), torch.arange(n)] += 100
        force = torch.zeros_like(x)
        for radius in (.02, .05, .2):
            logits = -d / radius
            affinity = (logits.softmax(-1) * logits.softmax(-2)).clamp_min(1e-6).sqrt()
            neg, positive = affinity[:, :, :n], affinity[:, :, n:]
            coeff = torch.cat([-neg * positive.sum(-1, keepdim=True),
                               positive * neg.sum(-1, keepdim=True)], -1)
            f = coeff @ t - coeff.sum(-1, keepdim=True) * x
            force += f / f.square().mean().clamp_min(1e-8).sqrt()
        goal = x + force
    return (gen / coord_scale - goal).square().mean()


class Net(nn.Module):
    def __init__(self, dim, stochastic=False):
        super().__init__()
        self.stochastic = stochastic
        self.net = nn.Sequential(nn.Linear(dim + (8 if stochastic else 0), 192),
                                 nn.SiLU(), nn.Linear(192, 192), nn.SiLU(),
                                 nn.Linear(192, 6))

    def forward(self, c, z=None):
        if self.stochastic:
            if z is None:
                z = torch.randn(*c.shape[:-1], 8, device=c.device)
            c = torch.cat([c, z], -1)
        return self.net(c)


def read_data(path):
    frames = {}
    def inspect(blob):
        with zipfile.ZipFile(io.BytesIO(blob)) as archive:
            for name in archive.namelist():
                if name.lower().endswith('.zip'):
                    inspect(archive.read(name))
                elif name.lower().endswith('.csv') and 'PRSA_Data_' in name:
                    df = pd.read_csv(io.BytesIO(archive.read(name)))
                    if 'O3' in df:
                        frames[str(df.station.iloc[0])] = df
    inspect(path.read_bytes())
    if not frames:
        raise RuntimeError('No PRSA station CSV files in archive')
    return frames


def prepare(path, out):
    frames = read_data(path)
    # Selection uses training-period O3 missingness only.
    def missing(df):
        date = pd.to_datetime(df[['year', 'month', 'day', 'hour']])
        return float(df.loc[date < '2015-03-01', 'O3'].isna().mean())
    station = min(frames, key=lambda s: (missing(frames[s]), s))
    df = frames[station].copy()
    df.index = pd.to_datetime(df[['year', 'month', 'day', 'hour']])
    df = df.sort_index().asfreq('h')
    cols = ['PM2.5','PM10','SO2','NO2','CO','O3','TEMP','PRES','DEWP','RAIN','WSPM']
    raw = df[cols].astype(float)
    train_rows = raw.index < '2015-03-01'
    mean = raw.loc[train_rows].mean()
    std = raw.loc[train_rows].std().clip(lower=1e-5)
    scaled = (raw - mean) / std
    # Wind is cyclic. Category mapping is physical, not fitted on test data.
    directions = ['N','NNE','NE','ENE','E','ESE','SE','SSE','S','SSW','SW','WSW','W','WNW','NW','NNW']
    angle = df.wd.map({w: i * 2*np.pi/16 for i,w in enumerate(directions)})
    auxiliary = np.column_stack([np.sin(angle), np.cos(angle),
        np.sin(2*np.pi*df.index.hour/24), np.cos(2*np.pi*df.index.hour/24),
        np.sin(2*np.pi*df.index.dayofyear/365.25), np.cos(2*np.pi*df.index.dayofyear/365.25)])
    base = np.column_stack([scaled.to_numpy(), auxiliary])
    observed = np.isfinite(base).astype('float32')
    base = np.nan_to_num(base).astype('float32')
    ozone = cols.index('O3')
    splits = {}
    metadata = {'station':station,'units':'ug/m3','window':48,'gap':[21,27],
        'train_end':'2015-03-01','val_end':'2016-03-01',
        'station_selection':'minimum training O3 missingness',
        'data_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
        'features':cols + ['wind_sin','wind_cos','hour_sin','hour_cos','year_sin','year_cos'],
        'train_mean':mean.to_dict(),'train_std':std.to_dict()}
    for name,lo,hi in [('train','2013-03-01','2015-03-01'),
                       ('val','2015-03-01','2016-03-01'),
                       ('test','2016-03-01','2017-03-01')]:
        indices = np.flatnonzero((df.index >= lo) & (df.index < hi))
        cs, ys, bs, dates = [], [], [], []
        # Non-overlapping eval windows avoid scoring identical hours repeatedly.
        stride = 3 if name == 'train' else 48
        for start in range(int(indices[0]), int(indices[-1])-46, stride):
            if start+47 > indices[-1]:
                continue
            y = scaled.iloc[start+21:start+27, ozone].to_numpy()
            endpoints = scaled.iloc[[start+20,start+27],ozone].to_numpy()
            if not np.isfinite(y).all() or not np.isfinite(endpoints).all():
                continue
            v, m = base[start:start+48].copy(), observed[start:start+48].copy()
            v[21:27,ozone] = 0
            m[21:27,ozone] = 0
            baseline = np.linspace(*endpoints, 8)[1:-1]
            cs.append(np.r_[v.ravel(),m.ravel()])
            ys.append(y)
            bs.append(baseline)
            dates.append(str(df.index[start+21]))
        splits[name] = [np.asarray(x,dtype='float32') for x in (cs,ys,bs)]
        metadata[name+'_n'] = len(cs)
        metadata[name+'_dates'] = dates
        if not cs:
            raise RuntimeError('Empty split '+name)
    (out/'data_metadata.json').write_text(json.dumps(metadata,indent=2))
    return splits, metadata


def metrics(samples, truth):
    median = np.median(samples,axis=1)
    lo, hi = np.quantile(samples,[.05,.95],axis=1)
    # Empirical CRPS, unbiased U-statistic pair term.
    k = samples.shape[1]
    crps = np.abs(samples-truth[:,None]).mean()
    if k>1:
        ordered = np.sort(samples,axis=1)
        coeff = (2*np.arange(k)-k+1)[None,:,None]
        crps -= (ordered*coeff).sum(1).mean()/(k*(k-1))
    return {'MAE':float(np.abs(median-truth).mean()),
        'RMSE':float(np.sqrt(((median-truth)**2).mean())),
        'CRPS':float(crps),'coverage90':float(((truth>=lo)&(truth<=hi)).mean()),
        'width90':float((hi-lo).mean()),'sample_std':float(samples.std(1).mean())}


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--steps',type=int,default=3000)
    ap.add_argument('--baseline-steps',type=int,default=1200)
    ap.add_argument('--seed',type=int,default=42)
    ap.add_argument('--out',default='runs/pilot42')
    args=ap.parse_args()
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    torch.set_num_threads(4)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    out=Path(args.out); out.mkdir(parents=True,exist_ok=True)
    data,meta=prepare(Path('data/raw/beijing.zip'),out)
    c,y,b=data['train']
    # Train-only PCA avoids using a huge raw context to define neighbourhoods.
    pca=PCA(n_components=24,random_state=args.seed,svd_solver='randomized').fit(c)
    contexts={s:pca.transform(v[0]).astype('float32') for s,v in data.items()}
    pscale=contexts['train'].std(0).clip(.1)
    contexts={s:v/pscale for s,v in contexts.items()}
    near=NearestNeighbors(n_neighbors=16).fit(contexts['train'])
    neighbours=near.kneighbors(contexts['train'],return_distance=False)
    tc=torch.tensor(contexts['train'],device=device)
    ty=torch.tensor(y-b,device=device)
    mean_net=Net(tc.shape[1]).to(device)
    opt=torch.optim.AdamW(mean_net.parameters(),lr=3e-4,weight_decay=1e-4)
    best=float('inf'); log=[]
    def val_mean():
        with torch.no_grad():
            pred=mean_net(torch.tensor(contexts['val'],device=device)).cpu().numpy()+data['val'][2]
        return float(((pred-data['val'][1])**2).mean())
    for step in range(args.baseline_steps):
        idx=torch.randint(len(tc),(128,),device=device)
        loss=F.mse_loss(mean_net(tc[idx]),ty[idx])
        opt.zero_grad(); loss.backward(); opt.step()
        if (step+1)%100==0 or step+1==args.baseline_steps:
            score=val_mean()
            print(json.dumps({'phase':'baseline','step':step+1,'val_mse':score}),flush=True)
            if score<best:
                best=score; torch.save(mean_net.state_dict(),out/'baseline.pt')
    mean_net.load_state_dict(torch.load(out/'baseline.pt',weights_only=True))
    mean_net.eval()
    with torch.no_grad():
        centers=mean_net(tc)
    residual=ty-centers
    gen=Net(tc.shape[1],True).to(device)
    # Start around the deterministic reconstruction with nonzero noise response.
    opt=torch.optim.AdamW(gen.parameters(),lr=1e-4,weight_decay=1e-4)
    best=float('inf'); started=time.time()
    def sample(split,k=32,shuffle=False):
        cc=torch.tensor(contexts[split],device=device)
        if shuffle:
            cc=cc[torch.randperm(len(cc),device=device)]
        with torch.no_grad():
            pred=[]
            for chunk in cc.split(128):
                expanded=chunk[:,None].expand(-1,k,-1)
                pred.append((mean_net(chunk)[:,None]+gen(expanded)).cpu().numpy())
        result=np.concatenate(pred)+data[split][2][:,None]
        return np.maximum(result*meta['train_std']['O3']+meta['train_mean']['O3'],0)
    def truth(split):
        return data[split][1]*meta['train_std']['O3']+meta['train_mean']['O3']
    rng=np.random.default_rng(args.seed)
    for step in range(args.steps):
        idx=rng.integers(len(tc),size=64)
        cc=tc[idx,None].expand(-1,16,-1)
        generated=gen(cc)
        positives=residual[torch.tensor(neighbours[idx],device=device)]
        loss=drift_loss(generated,positives)
        if not torch.isfinite(loss):
            raise RuntimeError('Non-finite drifting loss')
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(gen.parameters(),1); opt.step()
        if (step+1)%200==0 or step+1==args.steps:
            # Fork RNG to avoid evaluation changing subsequent training noise.
            with torch.random.fork_rng(devices=[0] if device=='cuda' else []):
                torch.manual_seed(123)
                score=metrics(sample('val'),truth('val'))
            row={'phase':'drift','step':step+1,'loss':float(loss),**score}
            log.append(row); print(json.dumps(row),flush=True)
            if score['CRPS']<best:
                best=score['CRPS']; torch.save(gen.state_dict(),out/'drifting.pt')
    gen.load_state_dict(torch.load(out/'drifting.pt',weights_only=True)); gen.eval()
    torch.manual_seed(456)
    generated=sample('test',64)
    yy=truth('test')
    baseline=data['test'][2]*meta['train_std']['O3']+meta['train_mean']['O3']
    with torch.no_grad():
        deterministic=mean_net(torch.tensor(contexts['test'],device=device)).cpu().numpy()
    deterministic=(deterministic+data['test'][2])*meta['train_std']['O3']+meta['train_mean']['O3']
    deterministic=deterministic.clip(0)
    result={'config':vars(args),'device':device,'torch':torch.__version__,
        'station':meta['station'],'elapsed_drift_seconds':time.time()-started,
        'interpolation':metrics(baseline[:,None],yy),
        'deterministic':metrics(deterministic[:,None],yy),
        'conditional_drifting':metrics(generated,yy),
        'shuffled_drift_context':metrics(sample('test',64,True),yy),
        'limitations':['nearest-neighbour conditional approximation',
        'single station and seed; not evidence of novel atmospheric mechanism',
        'offline imputation uses observations after gap; not forecasting',
        'no diffusion comparison in pilot; training-only PCA contexts']}
    # Inference timing is generator-only and excludes PCA / data transfer.
    cc=torch.tensor(contexts['test'][:64],device=device)[:,None].expand(-1,64,-1)
    with torch.no_grad():
        for _ in range(5): gen(cc)
        if device=='cuda': torch.cuda.synchronize()
        start=time.perf_counter()
        for _ in range(50): gen(cc)
        if device=='cuda': torch.cuda.synchronize()
        result['generator_ms_per_4096_samples']=(time.perf_counter()-start)*1000/50
    np.savez_compressed(out/'predictions.npz',truth=yy,samples=generated,
                        interpolation=baseline,deterministic=deterministic)
    np.savez_compressed(out/'preprocessing.npz',pca_components=pca.components_,
                        pca_mean=pca.mean_,pca_scale=pscale)
    (out/'metrics.json').write_text(json.dumps(result,indent=2))
    (out/'training.json').write_text(json.dumps(log,indent=2))
    fig,axes=plt.subplots(3,1,figsize=(10,9))
    # Fixed quantiles of truth mean; no cherry-picking based on model errors.
    order=np.argsort(yy.mean(1))
    for ax,q in zip(axes,[.1,.5,.9]):
        i=order[int(q*(len(order)-1))]
        lo,hi=np.quantile(generated[i],[.05,.95],axis=0)
        ax.fill_between(range(6),lo,hi,alpha=.25,label='90% sample interval')
        ax.plot(yy[i],'ko-',label='Observed truth')
        ax.plot(baseline[i],'--',label='Linear interpolation')
        ax.plot(deterministic[i],label='Deterministic MLP')
        ax.plot(np.median(generated[i],axis=0),label='Drifting median')
        ax.set_title(meta['station']+' '+meta['test_dates'][i]); ax.set_ylabel('O3 (ug/m3)')
    axes[0].legend(fontsize=8); axes[-1].set_xlabel('Hour within 6-hour gap')
    fig.tight_layout(); fig.savefig(out/'reconstruction.png',dpi=160)
    print('FINAL '+json.dumps(result),flush=True)


if __name__=='__main__': main()
