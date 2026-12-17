"""Minute-order tests for the frozen four-lead development split."""
from itertools import permutations
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
import torch
from scipy.special import expit
from forecasting.four_channel.balance_five import CASES, SEEDS, OUT, train, load_case, scores

from eeg_pipeline.chbmit_paths import TEMPORAL_ORDER as DEST, EEG_SIGNALS
ORDERS=list(permutations(range(5)))
LAST=[j for j,p in enumerate(ORDERS) if p[-1]==4]


def shuffle(x,seed,epoch):
    g=torch.Generator().manual_seed(1000*seed+epoch)
    idx=torch.rand((len(x),5),generator=g).argsort(1)
    return x[torch.arange(len(x))[:,None],idx]


def flat(x):
    return x.mean(1,keepdim=True).repeat(1,5,1)


@torch.no_grad()
def predict(net,x):
    return expit(net(x).numpy().astype(float))


def permutations_of(net,v):
    return np.stack([predict(net,v[:,p,:]) for p in ORDERS])


def event_score(p,mask,neg):
    if not neg.any():
        return np.nan
    z=np.sort(p[neg])
    return (np.searchsorted(z,p[mask],side='left')+np.searchsorted(z,p[mask],side='right')).mean()/(2*len(z))


def worker(job):
    case,seed=job
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    x,y,v,d=load_case(case)
    ref=pd.read_csv(OUT/'results'/f'{case}_logits.csv',float_precision='round_trip')
    for k in ['record','local','y','t']:
        np.testing.assert_array_equal(d[k],ref[k])
    model=train(x,y,v,seed,'focal',return_model=True)
    perms=permutations_of(model,v)
    orig=perms[0]
    np.testing.assert_allclose(orig,expit(ref[f'focal_{seed}']),atol=1e-6)
    fixed=predict(model,flat(v))
    mixed=train(x,y,v,seed,'focal',return_model=True,epoch_transform=shuffle)
    flatnet=train(flat(x),y,flat(v),seed,'focal',return_model=True)
    methods=dict(original=orig,reverse=perms[-1],perm120=perms,last24=perms[LAST],
                 symmetric=perms.mean(0),constant=fixed,train_shuffle=predict(mixed,v),
                 train_symmetric=permutations_of(mixed,v).mean(0),train_mean=predict(flatnet,flat(v)))
    meta=dict(case=case,seed=seed)
    rows,events=[],[]
    val=ref.y.to_numpy()
    masks={}
    for eid,g in ref[ref.y==1].groupby('event'):
        pos=ref.event.eq(eid).to_numpy()
        early=((ref.record==g.record.iloc[0]) & (ref.y==0) & (ref.local>=300) &
               (ref.local<=g.local.min()-300)).to_numpy()
        masks[eid]=(pos,early)
    assert sum(m.sum() for m,_ in masks.values())==val.sum()
    for mode,arr in methods.items():
        for i,p in enumerate(np.atleast_2d(arr)):
            tag=dict(**meta,mode=mode,idx=i)
            rows.append(dict(**tag,**scores(val,p),mad=np.mean(abs(orig-p)),
                             pos_mad=np.mean(abs(orig[val==1]-p[val==1])),
                             pos_score=p[val==1].mean()))
            for eid,(mask,early) in masks.items():
                events.append(dict(**tag,event=eid,n=int(mask.sum()),early_n=int(early.sum()),
                    win=event_score(p,mask,val==0),early_win=event_score(p,mask,early),
                    score=p[mask].mean(),mad=np.mean(abs(orig[mask]-p[mask]))))
    print(case,seed,'verified',flush=True)
    out={k:a for k,a in methods.items() if a.ndim==1}
    return rows,events,dict(**out,perm_mad=np.abs(perms-orig).mean(0),min_score=perms.min(0),max_score=perms.max(0))


def main():
    folder=DEST/'results'
    folder.mkdir(exist_ok=True,parents=True)
    jobs=[(c,s) for c in reversed(CASES) for s in SEEDS]
    rows,events,outputs=[],[],[]
    with ProcessPoolExecutor(max_workers=4) as pool:
        for (case,seed),(a,b,signals) in zip(jobs,pool.map(worker,jobs)):
            rows.extend(a)
            events.extend(b)
            outputs.append(pd.DataFrame(signals).assign(case=case,seed=seed))
    for name,parts in [('metrics',pd.DataFrame(rows)),('event_runs',pd.DataFrame(events)),
                       ('scores',pd.concat(outputs))]:
        parts.to_csv(folder/f'{name}.csv.gz',index=False)


def summarize():
    folder=DEST/'results'
    m=pd.read_csv(folder/'metrics.csv.gz')
    e=pd.read_csv(folder/'event_runs.csv.gz')
    temp=folder/'scores.csv.gz'
    pred=pd.read_csv(temp if temp.exists() else folder/'endpoints.csv.gz',float_precision='round_trip')
    pred=pred.drop(columns=['record','local','event','y'],errors='ignore')
    keys=['case','seed','mode']
    assert len(m)==12*(120+24+7) and e.event.nunique()==7
    assert not m.duplicated(keys+['idx']).any()
    byseed=m.drop(columns='idx').groupby(keys).mean()
    bycase=byseed.groupby(['case','mode']).mean()
    macro=bycase.groupby('mode').mean()
    ev=e.drop(columns='idx').groupby(keys+['event']).mean().groupby(['event','mode']).mean()
    assert ev.xs('original',level=1).n.sum()==147
    prev=pd.read_csv(OUT/'results/by_case.csv').query("mode=='focal'").set_index('case')
    np.testing.assert_allclose(bycase.xs('original',level=1)[['brier','auc','ap']],prev[['brier','auc','ap']])
    old=pd.read_csv(EEG_SIGNALS/'order.csv')
    assert len(pred)==5206*3
    endpoint=[]
    for (case,seed),block in pred.groupby(['case','seed']):
        ref=pd.read_csv(OUT/'results'/f'{case}_logits.csv',float_precision='round_trip')
        assert len(ref)==len(block)
        target=ref.y.to_numpy()
        for mode in ('original','constant','train_shuffle','train_mean','symmetric','train_symmetric','reverse'):
            a=block[mode].to_numpy()
            b=byseed.loc[case,seed,mode]
            np.testing.assert_allclose(np.mean((a-target)**2),b.brier)
            wins=np.mean((a[target==1,None]>a[None,target==0])+.5*(a[target==1,None]==a[None,target==0]))
            np.testing.assert_allclose(wins,b.auc)
        if case=='chb10':
            for rid in ('chb10_31','chb10_38'):
                q=old[(old.run==f'focal_{seed}')&(old.record==rid)]
                arr=block[ref.record.to_numpy()==rid]
                np.testing.assert_allclose(arr[['original','constant','symmetric']],q[['original','constant','permuted']],atol=1e-5)
        endpoint.append(pd.concat([ref[['record','local','event','y']],block.reset_index(drop=True)],axis=1))
    if temp.exists():
        pd.concat(endpoint).to_csv(folder/'endpoints.csv.gz',index=False)
        temp.unlink()
    stats=pd.concat(endpoint)
    stats['span']=stats.max_score-stats.min_score
    stats.groupby('event')[['span','perm_mad']].mean().to_csv(folder/'sensitivity.csv')
    for name,table in [('by_seed',byseed),('by_case',bycase),('macro',macro),('events',ev)]:
        table.to_csv(folder/f'{name}.csv')
    print(macro.round(5).to_string())
    for col in ['auc','brier']:
        print(bycase[col].unstack(0).round(4).to_string())
    for col in ['win','score','early_win']:
        print(ev[col].unstack()[['original','perm120','constant','train_shuffle','train_mean']].round(3).to_string())
    print('seed means')
    print(byseed.groupby(['mode','seed']).mean().auc.unstack().round(4))
    print('permutation rank')
    perm=m[m['mode']=='perm120'].groupby('idx').mean(numeric_only=True)
    print(perm.rank().loc[0])


if __name__=='__main__':
    import sys
    if '--summary' not in sys.argv:
        main()
    summarize()
