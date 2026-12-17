"""Patient-specific history and negative-sampling comparisons."""
import sys
import numpy as np
import pandas as pd
import torch
from scipy.special import expit, logit
from sklearn.preprocessing import StandardScaler
from .four_compare import TCN, SEEDS, logistic, scores, matched
from .joined_four import RUN, CASES, DEST, read


def sampling(df):
    neg = df[df.y==0]
    rep = np.arange(len(df))
    for _,group in neg.groupby(['record',neg.local//300]):
        rep[group.index] = group.index[len(group)//2]
    assert np.array_equal(df.y.to_numpy()[rep],df.y.to_numpy())
    return rep


def train_net(x,y,tr,rep,seed,mode,tag):
    torch.manual_seed(seed)
    n = tr.sum()
    assert tr[:n].all()
    rate = y[:n].mean()
    model = TCN(rate)
    scaler = StandardScaler().fit(x[:n].reshape(-1,20))
    z = torch.from_numpy(scaler.transform(x.reshape(-1,20)).reshape(x.shape)).float()
    labels = torch.from_numpy(y).float()
    ids = {'full':np.arange(n),'thin':rep,'down':np.unique(rep)}[mode]
    shift = logit(rate)-logit(y[ids].mean())
    pool = torch.from_numpy(ids)
    opt = torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01)
    loss = torch.nn.BCEWithLogitsLoss()
    for _ in range(20):
        order = torch.cat([pool[torch.randperm(len(pool))] for _ in range(int(np.ceil(n/len(pool))))])[:n]
        for batch in order.split(64):
            opt.zero_grad()
            loss(model(z[batch]),labels[batch]).backward()
            opt.step()
    torch.save(dict(weights=model.state_dict(),mean=torch.tensor(scaler.mean_),
                    scale=torch.tensor(scaler.scale_),shift=float(shift)),RUN/'checkpoints'/f'{tag}_{mode}_{seed}.pt')
    model.eval()
    with torch.no_grad():
        logits = model(z[n:]).numpy().astype(float)
    return expit(logits+shift),expit(logits)


def run(case):
    for sub in ['results','checkpoints']:
        (RUN/sub).mkdir(exist_ok=True)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    plan = read(DEST/'gap_audit.json')[case]
    with np.load(RUN/'data'/f'{case}.npz') as f:
        meta = pd.DataFrame({k:f[k] for k in f.files if k!='x'})
        data = f['x']
    bg = data[meta.groupby('record').t.transform('idxmin').to_numpy(),0]
    rows, pairs, frames = [],[],[]
    for scope,h in [('common',15),('common',10),('common',5),('primary',15)]:
        if scope=='primary' and meta.common.all():
            rows.extend([dict(r,scope='primary') for r in rows if r['history']==15 and r['model'] in ('prior','power','background','full')])
            frames.append(frames[0].assign(scope='primary'))
            continue
        keep = meta.common.to_numpy() if scope=='common' else np.ones(len(meta),bool)
        df = meta[keep].reset_index(drop=True)
        tr,y = df.train.to_numpy(),df.y.to_numpy()
        val = df[~tr].reset_index(drop=True).copy()
        x = data[keep,-h:]
        t = np.arange(h)-(h-1)/2
        z = np.column_stack([x.mean(1),np.einsum('ntc,t->nc',x,t)/(t@t)])
        rep = sampling(df[tr])
        pred = dict(prior=np.full(len(val),y[tr].mean()),background=logistic(bg[keep],y,tr),
                    power=logistic(z,y,tr))
        for mode in (['full'] if scope=='primary' else ['full','thin','down']):
            for seed in SEEDS:
                p,raw = train_net(x,y,tr,rep,seed,mode,f'{case}_{scope}_{h}')
                pred[f'{mode}_{seed}'] = p
                if mode=='down':
                    pred[f'raw_{seed}'] = raw
        info = dict(case=case,scope=scope,history=h,train_n=int(tr.sum()),train_pos=int(y[tr].sum()),
                    thin_neg=int(len(np.unique(rep))-y[tr].sum()),val_n=len(val),val_pos=int(val.y.sum()))
        for name,p in pred.items():
            assert np.isfinite(p).all()
            val[name] = p
            rows.append(dict(**info,model=name.split('_')[0],run=name,**scores(y[~tr],p)))
        frames.append(val.assign(scope=scope,history=h))
        print(case,scope,h,'complete',flush=True)
    main = frames[-1]
    for pair in plan['pairs']:
        if pair['split']!='validation':
            continue
        a,b = matched(main,pair)
        ids = np.r_[a,b]
        for name in ['prior','background','power']+[f'full_{s}' for s in SEEDS]:
            p = main[name].to_numpy()
            pairs.append(dict(case=case,run=name,**pair,n=len(a),win=np.mean((p[a]>p[b])+.5*(p[a]==p[b])),
                              **scores(main.y.to_numpy()[ids],p[ids])))
    pd.DataFrame(rows).to_csv(RUN/'results'/f'{case}_metrics.csv',index=False)
    pd.DataFrame(pairs).to_csv(RUN/'results'/f'{case}_pairs.csv',index=False)
    pd.concat(frames).to_csv(RUN/'results'/f'{case}_predictions.csv',index=False)



def summarize():
    from scipy.stats import rankdata
    folder = RUN/'results'
    tables = []
    for case in CASES:
        metrics = pd.read_csv(folder/f'{case}_metrics.csv')
        frames = pd.read_csv(folder/f'{case}_predictions.csv',float_precision='round_trip')
        with np.load(RUN/'data'/f'{case}.npz') as data:
            for (scope,h),v in frames.groupby(['scope','history']):
                keep = ~data['train']
                if scope=='common':
                    keep &= data['common']
                for name in ['record','local','y','t']:
                    np.testing.assert_array_equal(v[name],data[name][keep])
                subset = metrics[(metrics.scope==scope)&(metrics.history==h)]
                assert len(subset)==(15 if scope=='common' else 6)
                for row in subset.itertuples():
                    p = v[row.run].to_numpy()
                    y = v.y.to_numpy()
                    n = int(y.sum())
                    auc = (rankdata(p)[y==1].sum()-n*(n+1)/2)/(n*(len(y)-n))
                    np.testing.assert_allclose([auc,np.mean((p-y)**2)],[row.auc,row.brier],atol=1e-10)
        assert len(metrics)==51
        tables.append(metrics)
    metrics = pd.concat(tables)
    fields = ['brier','auc','ap','risk','rate']
    keys = ['scope','history','model']
    avg = metrics.groupby(keys+['case'])[fields].mean()
    avg.to_csv(folder/'by_case.csv')
    macro = avg.groupby(keys).mean()
    macro.to_csv(folder/'macro.csv')
    print(macro.round(5).to_string())
    print(avg.brier.unstack().round(4).to_string())
    print(metrics[metrics.model=='prior'].drop_duplicates(['case','scope']).iloc[:,:8].to_string(index=False))


if __name__=='__main__':
    if sys.argv[1]=='summary':
        summarize()
    else:
        assert sys.argv[1] in CASES
        run(sys.argv[1])
