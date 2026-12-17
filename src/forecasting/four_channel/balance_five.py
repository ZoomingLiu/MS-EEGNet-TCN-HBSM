"""Reproducible patient-specific imbalance experiment on fixed common endpoints."""
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.special import expit, logit
from sklearn.preprocessing import StandardScaler
from .joined_four import RUN, CASES
from .four_compare import TCN, SEEDS, scores

from eeg_pipeline.chbmit_paths import CLASS_BALANCE as OUT
MODES = ('bce','sqrt','balanced','focal','random1','random3','random5','random10','hard3')


def cycle(ids,count,generator):
    return torch.cat([ids[torch.randperm(len(ids),generator=generator)]
                      for _ in range((count+len(ids)-1)//len(ids))])[:count]


def sample(pos,neg,count,seed,epoch,hard_scores=None):
    # Local generator keeps positive draws identical between mining and random.
    gen = torch.Generator().manual_seed(seed*100+epoch)
    positives = cycle(pos,count,gen)
    k = len(pos)+len(neg)-count
    if hard_scores is None:
        negatives = cycle(neg,k,gen)
    else:
        ranked = neg[torch.argsort(hard_scores,descending=True,stable=True)]
        top = k//2
        negatives = torch.cat((ranked[:top],cycle(ranked[top:],k-top,gen)))
    ids = torch.cat((positives,negatives))
    return ids[torch.randperm(len(ids),generator=gen)]


def load_case(case):
    with np.load(RUN/'data'/f'{case}.npz') as d:
        mask = d['common']
        x = d['x'][mask,-5:]
        train = d['train'][mask]
        n = int(train.sum())
        assert train[:n].all() and d['t'][mask][n-1]+900 < d['t'][mask][n]-300
        y = d['y'][mask]
        previous = pd.read_csv(RUN/'results'/f'{case}_predictions.csv',float_precision='round_trip')
        val = previous.query("scope=='common' and history==5").copy()
        for k in ('record','t','local','y'):
            np.testing.assert_array_equal(val[k],d[k][mask][n:])
    scaler = StandardScaler().fit(x[:n].reshape(-1,20))
    z = torch.from_numpy(scaler.transform(x.reshape(-1,20)).reshape(x.shape)).float()
    return z[:n],torch.from_numpy(y[:n]).float(),z[n:],val


def train(x,y,v,seed,mode,*,return_model=False,epoch_transform=None):
    torch.manual_seed(seed)
    n = len(y)
    pos,neg = torch.where(y==1)[0],torch.where(y==0)[0]
    rate = len(pos)/n
    ratio = len(neg)/len(pos)
    weight = {'sqrt':np.sqrt(ratio),'balanced':ratio}.get(mode,1.)
    sampled = mode.startswith(('random','hard'))
    count = round(n/(1+int(mode.removeprefix('random').removeprefix('hard')))) if sampled else len(pos)
    shift = logit(rate)-logit(count/n) if sampled else -np.log(weight)
    net = TCN(rate)
    opt = torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.01)
    criterion = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(float(weight)) if weight!=1 else None)
    for epoch in range(20):
        if sampled:
            with torch.no_grad():
                hard = net(x[neg]) if mode=='hard3' and epoch>=2 else None
            order = sample(pos,neg,count,seed,epoch,hard)
        else:
            order = torch.randperm(n)
        assert len(order)==n and int(y[order].sum())==count
        inputs=x if epoch_transform is None else epoch_transform(x,seed,epoch)
        for ids in order.split(64):
            opt.zero_grad()
            logits = net(inputs[ids])
            if mode=='focal':
                ce = F.binary_cross_entropy_with_logits(logits,y[ids],reduction='none')
                loss = (ce*(-torch.expm1(-ce)).square()).mean()
            else:
                loss = criterion(logits,y[ids])
            loss.backward()
            opt.step()
    net.eval()
    with torch.no_grad():
        pred = net(v).numpy().astype(float)
    assert np.isfinite(pred).all()
    if return_model:
        return net
    return pred,float(shift),count,float(weight)


def worker(task):
    case,mode = task
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    x,y,v,val = load_case(case)
    rows,outputs = [],{}
    for seed in SEEDS:
        logits,shift,count,weight = train(x,y,v,seed,mode)
        if mode=='bce':
            np.testing.assert_allclose(expit(logits),val[f'full_{seed}'],atol=1e-6)
        target = val.y.to_numpy()
        raw = expit(logits)
        adj = expit(logits+shift)
        rows.append(dict(case=case,mode=mode,seed=seed,train_n=len(y),original_pos=int(y.sum()),
                         sampled_pos=count,weight=weight,shift=shift,**scores(target,raw),
                         shifted_brier=np.mean((adj-target)**2),shifted_risk=adj.mean()))
        outputs[f'{mode}_{seed}'] = logits
    print(case,mode,flush=True)
    return rows,outputs


def main():
    from concurrent.futures import ProcessPoolExecutor
    tasks = [(c,m) for m in MODES for c in reversed(CASES)]
    rows,outputs = [],{c:{} for c in CASES}
    with ProcessPoolExecutor(max_workers=4) as pool:
        for result,values in pool.map(worker,tasks):
            rows.extend(result)
            outputs[result[0]['case']].update(values)
    (OUT/'results').mkdir(exist_ok=True,parents=True)
    for case in CASES:
        _,_,_,val = load_case(case)
        base = val[['record','t','local','event','y','prior','power']].reset_index(drop=True)
        for mode in ['prior','power']:
            rows.append(dict(case=case,mode=mode,seed=0,**scores(base.y.to_numpy(),base[mode].to_numpy())))
        pd.concat([base,pd.DataFrame(outputs[case])],axis=1).to_csv(OUT/'results'/f'{case}_logits.csv',index=False)
    pd.DataFrame(rows).to_csv(OUT/'results'/'runs.csv',index=False)



def summarize():
    from scipy.stats import rankdata
    folder = OUT/'results'
    runs = pd.read_csv(folder/'runs.csv',float_precision='round_trip')
    assert not runs.duplicated(['case','mode','seed']).any()
    assert len(runs)==len(CASES)*(len(MODES)*len(SEEDS)+2)
    for case in CASES:
        frame = pd.read_csv(folder/f'{case}_logits.csv',float_precision='round_trip')
        _,_,_,val = load_case(case)
        for k in ['record','t','y']:
            np.testing.assert_array_equal(frame[k],val[k])
        y = frame.y.to_numpy()
        n = y.sum()
        for r in runs[runs.case==case].itertuples():
            if r.seed:
                z = frame[f'{r.mode}_{r.seed}'].to_numpy()
                prob = expit(z)
                shifted = expit(z+r.shift)
                np.testing.assert_allclose(np.mean((shifted-y)**2),r.shifted_brier)
            else:
                prob = frame[r.mode].to_numpy()
            auc = (rankdata(prob)[y==1].sum()-n*(n+1)/2)/(n*(len(y)-n))
            idx = np.argsort(-prob)
            ends = np.r_[np.flatnonzero(np.diff(prob[idx])),len(y)-1]
            hits = np.cumsum(y[idx])[ends]
            ap = (np.diff(np.r_[0,hits])*hits/(ends+1)).sum()/n
            np.testing.assert_allclose([auc,ap,np.mean((prob-y)**2)],[r.auc,r.ap,r.brier],atol=1e-10)
    fields = ['brier','auc','ap','risk','rate','shifted_brier','shifted_risk']
    by_case = runs.groupby(['case','mode'])[fields].mean()
    by_case.to_csv(folder/'by_case.csv')
    macro = by_case.groupby('mode').mean()
    macro.to_csv(folder/'macro.csv')
    seeds = runs.groupby(['mode','seed'])[fields].mean()
    seeds.to_csv(folder/'by_seed.csv')
    print(macro.round(5).to_string())
    for col in ('auc','brier'):
        print(by_case[col].unstack(0).round(4).to_string())
    print(seeds.auc.unstack().round(4).to_string())


if __name__=='__main__':
    import sys
    if '--summary' not in sys.argv:
        main()
    summarize()
