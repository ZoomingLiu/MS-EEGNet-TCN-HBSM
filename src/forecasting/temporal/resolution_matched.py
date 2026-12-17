"""Post-hoc length-matched 60-step controls at 5 s resolution."""
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from .resolution_order import BASE,FOLDER,CASES,SEEDS,load_case,torch,train,predict,aggregate
from .resolution_summary import measure,win


def inside(x,seed,epoch):
    g=torch.Generator().manual_seed(1000*seed+epoch)
    idx=torch.rand((len(x),5,12),generator=g).argsort(2)+12*torch.arange(5)[None,:,None]
    return x[torch.arange(len(x))[:,None],idx.flatten(1)]


def worker(job):
    case,seed=job
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    _,y,_,d=load_case(case)
    with np.load(BASE/'data'/f'{case}.npz') as f:
        blocks=f['blocks']
    raw=aggregate(blocks,5)
    n=len(y)
    scale=StandardScaler().fit(raw[:n].reshape(-1,20))
    def transform(q):
        return torch.from_numpy(scale.transform(q.reshape(-1,20)).reshape(q.shape)).float()
    x=transform(raw)
    rep=transform(aggregate(blocks,60)).repeat_interleave(12,dim=1)
    clean=np.isfinite(blocks[n:]).all((1,2))
    pred={}
    with np.load(FOLDER/'predictions'/f'{case}_5_{seed}.npz') as prev:
        pred['original']=prev['original']
    for name,z,func in [('repeat60',rep,None),('shuffle_inside',x,inside)]:
        net=train(z[:n],y,z[n:],seed,'focal',return_model=True,epoch_transform=func)
        pred[name]=predict(net,z[n:])
    rows,events=[],[]
    target=d.y.to_numpy()
    for mode,p in pred.items():
        tag=dict(case=case,seed=seed,mode=mode)
        for scope,mask in [('all',np.ones(len(d),bool)),('clean',clean)]:
            rows.append(dict(**tag,scope=scope,**measure(p[mask],target[mask])))
        for eid in d.event.dropna().unique():
            if eid:
                events.append(dict(**tag,event=eid,win=win(p[None],d.event.eq(eid).to_numpy(),target==0)))
    print(case,seed,flush=True)
    return rows,events


if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=6) as pool:
        parts=list(pool.map(worker,[(c,s) for c in reversed(CASES) for s in SEEDS]))
    df,ev=[pd.DataFrame(sum(data,[])) for data in zip(*parts)]
    df.to_csv(FOLDER/'matched.csv',index=False)
    ev.to_csv(FOLDER/'matched_events.csv',index=False)
    print(df.groupby(['scope','mode'])[['auc','ap','brier']].mean())
    print(df[df.scope=='all'].groupby(['case','mode']).auc.mean().unstack())
    print(ev.groupby(['event','mode']).win.mean().unstack())
