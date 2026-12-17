"""Matched negative controls, score changes and common-background inference."""
from itertools import combinations
import numpy as np
import pandas as pd
import torch
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from preprocessing.channel_audit import cohort, SOURCE, read
from forecasting.four_channel.balance_five import load_case, train, SEEDS, CASES, RUN, OUT

from eeg_pipeline.chbmit_paths import RECORD_CONTROLS as DEST


def features(x):
    return np.column_stack([x.mean(1),np.einsum('ntc,t->nc',x,np.arange(5)-2)/10])


def predictors(case,ref):
    a,y,v,_=load_case(case)
    with np.load(RUN/'data'/f'{case}.npz') as d:
        x=d['x'][d['common'],-5:]
        tr=d['train'][d['common']]
        for k in ('record','t','local','y'):
            np.testing.assert_array_equal(d[k][d['common']][~tr],ref[k])
    z=features(x)
    scaler=StandardScaler().fit(z[tr])
    lr=LogisticRegression(C=.1,max_iter=2000,tol=1e-8).fit(scaler.transform(z)[tr],y.numpy())
    def linear(q):
        return lr.decision_function(scaler.transform(features(q)))
    np.testing.assert_allclose(expit(linear(x[~tr])),ref.power,atol=1e-8)
    yield 'power',x[~tr],linear
    for seed in SEEDS:
        net=train(a,y,v,seed,'focal',return_model=True)
        def neural(q):
            with torch.no_grad():
                return net(torch.from_numpy(q).float()).numpy().astype(float)
        col=f'focal_{seed}'
        np.testing.assert_allclose(neural(v.numpy()),ref[col],atol=1e-6)
        yield col,v.numpy(),neural


def match(local,idx,pool):
    dist=np.abs(local[idx,None]-local[None,pool])
    nearest=dist.argmin(1)
    ok=dist.min(1)<=15
    return idx[ok],pool[nearest[ok]]


def center(x,a,b,c,d):
    shift=(x[a].mean((0,1))-x[c].mean((0,1)))/2
    return x[b]-shift,x[d]+shift


def win(a,b):
    return (a>b)+.5*(a==b)


def compare(case):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    df=pd.read_csv(OUT/'results'/f'{case}_logits.csv',float_precision='round_trip')
    local=df.local.to_numpy()
    rec=df.record.to_numpy()
    y=df.y.to_numpy()
    controls={r['id']:np.flatnonzero((rec==r['id'])&(local>=300)&(y==0))
              for r in cohort()[0] if r['case']==case and not r['events']}
    controls={k:j for k,j in controls.items() if len(j)}
    pairs,direct,placebo,sensitivity=[],[],[],[]
    for run,x,fn in predictors(case,df):
        z=fn(x)
        p=expit(z)
        for rid in np.unique(rec[y==1]):
            late=np.flatnonzero((rec==rid)&(y==1)&(local>=300))
            early=np.flatnonzero((rec==rid)&(y==0)&(local>=300)&(local<=local[late].min()-300))
            info=dict(case=case,record=rid,model=run.split('_')[0],run=run)
            blocks={}
            for name,pool in controls.items():
                b,d=match(local,late,pool)
                if not len(b):
                    continue
                for i,j in zip(b,d):
                    direct.append(dict(**info,idx=i,control=name,allwin=win(p[i],p[pool]).mean(),
                                      timewin=float(win(p[i],p[j]))))
                # Alternative: last 10 earlier negatives, drop overlapping positive inputs.
                available=np.flatnonzero((rec==rid)&(y==0)&(local>=300)&(local<local[late].min()))[-10:]
                aa,cc=match(local,available,pool)
                if len(aa):
                    keep=(local[b]-local[aa].max()>=300)&(local[d]-local[cc].max()>=300)
                    bb,dd=b[keep],d[keep]
                    if len(bb):
                        delta=lambda v: v[bb].mean()-v[aa].mean()-v[dd].mean()+v[cc].mean()
                        sensitivity.append(dict(**info,control=name,early=len(aa),late=len(bb),
                                                recent=delta(p),recent_logit=delta(z)))
                a,c=match(local,early,pool)
                if not len(a):
                    continue
                assert local[d].min()-local[c].max()>=300
                blocks[name]=(dict(zip(a,c)),dict(zip(b,d)))
                u,w=center(x,a,b,c,d)
                zu,zw=fn(u),fn(w)
                de=p[b].mean()-p[a].mean()
                dc=p[d].mean()-p[c].mean()
                dz=z[b].mean()-z[a].mean()-z[d].mean()+z[c].mean()
                pairs.append(dict(**info,control=name,n_early=len(a),n_late=len(b),
                    event_change=de,control_change=dc,did=de-dc,logit_did=dz,
                    base_gap=p[a].mean()-p[c].mean(),late_gap=p[b].mean()-p[d].mean(),
                    centered_gap=expit(zu).mean()-expit(zw).mean(),
                    original_win=win(p[b],p[d]).mean(),centered_win=win(zu,zw).mean(),
                    abs_gap=abs(p[b].mean()-p[d].mean()),abs_centered=abs(expit(zu).mean()-expit(zw).mean())))
            for first,second in combinations(blocks,2):
                changes=[]
                for j in (0,1):
                    left,right=blocks[first][j],blocks[second][j]
                    common=sorted(left.keys()&right.keys())
                    if not common:
                        break
                    changes.append([p[common].mean(),p[[left[k] for k in common]].mean(),
                                    p[[right[k] for k in common]].mean()])
                if len(changes)==2:
                    e,l,r=np.subtract(changes[1],changes[0])
                    placebo.append(dict(**info,first=first,second=second,
                        event_abs=(abs(e-l)+abs(e-r))/2,sham_abs=abs(l-r),higher=(float(e>l)+float(e>r))/2))
    print(case,'verified',flush=True)
    return pairs,direct,placebo,sensitivity


def profiles():
    onset={e['id']:e['onset_local'] for e in read(SOURCE/'events.json')}
    rows=[]
    for case in CASES:
        df=pd.read_csv(OUT/'results'/f'{case}_logits.csv')
        df['focal']=expit(df[[f'focal_{s}' for s in SEEDS]]).mean(axis=1)
        for event in df.event.dropna().unique():
            r=df.loc[df.event==event,'record'].iloc[0]
            g=df[(df.record==r)&(df.local>=300)]
            lead=onset[event]-g.local
            for k in range(12):
                part=g[(lead>k*300)&(lead<=(k+1)*300)]
                rows.append(dict(case=case,record=r,lead_min_exclusive=k*5,lead_min_inclusive=(k+1)*5,
                                 n=len(part),focal=part.focal.mean(),power=part.power.mean()))
    pd.DataFrame(rows).to_csv(DEST/'profiles.csv',index=False)


def main():
    profiles()
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(max_workers=4) as pool:
        results=list(pool.map(compare,CASES))
    pairs,direct,sham,sensitivity=[pd.DataFrame(sum(group,[])) for group in zip(*results)]
    keys=['case','record','model']
    pairs.to_csv(DEST/'contrasts.csv',index=False)
    assert direct.idx.groupby([direct.case,direct.run]).nunique().groupby(level=1).sum().eq(147).all()
    summary=direct.groupby(keys+['idx'])[['allwin','timewin']].mean().groupby(keys).mean()
    summary['controls']=direct.groupby(keys).control.nunique()
    summary['paired_controls']=pairs.groupby(keys).control.nunique()
    for table in (pairs,sham,sensitivity):
        summary=summary.join(table.groupby(keys).mean(numeric_only=True))
    summary.to_csv(DEST/'events.csv')
    bycase=summary.groupby(['case','model']).mean()
    bycase.to_csv(DEST/'cases.csv')
    print(summary[['did','recent','logit_did','recent_logit']].round(4).to_string())
    print(bycase.groupby('model').mean().round(4).to_string())


if __name__=='__main__':
    main()
