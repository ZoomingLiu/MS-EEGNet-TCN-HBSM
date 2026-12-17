"""Frozen four-channel comparisons. No validation-driven training decisions."""
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.preprocessing import StandardScaler
from .four_power import DEST, OUT, digest, read

SEEDS = (17,42,73)


class TCN(nn.Module):
    def __init__(self, rate):
        super().__init__()
        self.project = nn.Conv1d(20,16,1)
        self.blocks = nn.ModuleList([nn.Sequential(nn.ConstantPad1d((2*d,0),0),
            nn.Conv1d(16,16,3,dilation=d),nn.ReLU()) for d in (1,2,4)])
        self.head = nn.Linear(16,1)
        nn.init.constant_(self.head.bias,float(np.log(rate/(1-rate))))

    def forward(self,x):
        x = self.project(x.transpose(1,2))
        for block in self.blocks:
            x = x + block(x)
        return self.head(x.mean(-1)).flatten()


def fit_tcn(x,y,train,seed,case):
    torch.manual_seed(seed)
    model = TCN(y[train].mean())
    scaler = StandardScaler().fit(x[train].reshape(-1,20))
    data = torch.from_numpy(scaler.transform(x.reshape(-1,20)).reshape(x.shape)).float()
    target = torch.from_numpy(y).float()
    ids = torch.from_numpy(np.flatnonzero(train))
    opt = torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01)
    loss = nn.BCEWithLogitsLoss()
    for _ in range(20):
        for batch in ids[torch.randperm(len(ids))].split(64):
            opt.zero_grad()
            loss(model(data[batch]),target[batch]).backward()
            opt.step()
    torch.save(dict(weights=model.state_dict(),mean=torch.tensor(scaler.mean_),
                    scale=torch.tensor(scaler.scale_)),DEST/f'{case}_{seed}.pt')
    model.eval()
    with torch.no_grad():
        return torch.sigmoid(model(data[~train])).numpy().astype(float)


def logistic(x,y,train):
    scaler = StandardScaler().fit(x[train])
    z = scaler.transform(x)
    model = LogisticRegression(C=.1,max_iter=2000,tol=1e-8).fit(z[train],y[train])
    return model.predict_proba(z[~train])[:,1]


def matched(df,pair):
    pos = df.index[df.event==pair['event']].to_numpy()
    neg = df.index[(df.record==pair['control_record']) & (df.y==0)].to_numpy()
    dist = np.abs(df.local.to_numpy()[pos,None]-df.local.to_numpy()[None,neg])
    pick = neg[dist.argmin(1)]
    assert len(pos)>=10 and len(np.unique(pick))==len(pos) and dist.min(1).max()<=15
    return pos,pick


def scores(y,p):
    return dict(brier=np.mean((y-p)**2),auc=roc_auc_score(y,p),
                ap=average_precision_score(y,p),risk=p.mean(),rate=y.mean())


def run():
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    plan = read(OUT/'results.json')['histories']['15']['joint_4']
    rows, pairs, frames = [],[],[]
    for case in plan['paired']:
        with np.load(DEST/f'{case}.npz') as f:
            assert f['audit'].item()==digest(OUT/'results.json')
            x,y,bg,train = [f[k] for k in ('x','y','bg','train')]
            df = pd.DataFrame({k:f[k][~train] for k in ('record','local','event','y')})
        assert not df.duplicated(['record','local']).any()
        t = np.arange(15)-7
        features = np.column_stack([x.mean(1),np.einsum('ntc,t->nc',x,t)/(t@t)])
        pred = dict(prior=np.full(len(df),y[train].mean()),background=logistic(bg,y,train),
                    power=logistic(features,y,train))
        for seed in SEEDS:
            pred[f'tcn_{seed}'] = fit_tcn(x,y,train,seed,case)
        df['case'] = case
        for name,p in pred.items():
            df[name] = p
            info = dict(case=case,model=name.split('_')[0],run=name)
            rows.append(dict(**info,**scores(y[~train],p)))
            for pair in plan['pairs']:
                if pair['split']!='validation' or not pair['event'].startswith(case+'/'):
                    continue
                a,b = matched(df,pair)
                ids = np.r_[a,b]
                win = np.mean((p[a]>p[b])+.5*(p[a]==p[b]))
                pairs.append(dict(**info,**pair,n=len(a),win=win,
                                  **scores(df.y.to_numpy()[ids],p[ids])))
                df.loc[a,'matched_record'] = df.record.to_numpy()[b]
                df.loc[a,'matched_local'] = df.local.to_numpy()[b]
        frames.append(df)
        print('finished',case,flush=True)
    pd.concat(frames).to_csv(DEST/'predictions.csv',index=False)
    for name,table in [('metrics',rows),('paired',pairs)]:
        raw = pd.DataFrame(table)
        raw.to_csv(DEST/f'{name}.csv',index=False)
        avg = raw.groupby(['case','model']).mean(numeric_only=True)
        avg.to_csv(DEST/f'{name}_case.csv')
        macro = avg.groupby('model').mean()
        macro.to_csv(DEST/f'{name}_macro.csv')
        print(avg.round(5),macro.round(5))
    print('parameters',sum(p.numel() for p in TCN(.5).parameters()))


if __name__=='__main__':
    run()
