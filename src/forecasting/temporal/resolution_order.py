"""Fixed-architecture multi-resolution temporal ablations."""
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from .resolution_data import BASE,aggregate
from .temporal_order import (torch,CASES,SEEDS,ORDERS,LAST,train,predict,load_case,
                             DEST as OLD)

FOLDER=BASE/'results'
RES=(5,15,30,60)


def shuffle(x,seed,epoch):
    g=torch.Generator().manual_seed(1000*seed+epoch)
    idx=torch.rand(x.shape[:2],generator=g).argsort(1)
    return x[torch.arange(len(x))[:,None],idx]


def flat(x,groups=1):
    b,t,c=x.shape
    return x.reshape(b,groups,t//groups,c).mean(2).repeat_interleave(t//groups,1)


def orders(n,kind):
    if n==5:
        return ORDERS if kind=='all' else [ORDERS[j] for j in LAST]
    if kind=='within' and n==10:
        return [tuple(j for i in range(5) for j in ((2*i+1,2*i) if mask&(1<<i) else (2*i,2*i+1))) for mask in range(32)]
    rng=np.random.default_rng(20261217+n)
    result=[tuple(range(n))]
    while len(result)<(24 if kind=='last' else 120):
        if kind=='last':
            p=tuple(rng.permutation(n-1))+(n-1,)
        elif kind=='within':
            p=tuple(rng.permutation(g).tolist() for g in np.arange(n).reshape(5,-1))
            p=tuple(i for group in p for i in group)
        else:
            p=tuple(rng.permutation(n))
        if p not in result:
            result.append(p)
    return result


def evaluate(net,v,kind):
    return np.stack([predict(net,v[:,list(order),:]) for order in orders(v.shape[1],kind)])


def job(args):
    case,sec,seed=args
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    orig_x,y,orig_v,d=load_case(case)
    with np.load(BASE/'data'/f'{case}.npz') as f:
        blocks=f['blocks']
    n=len(y)
    raw=aggregate(blocks,sec)
    scale=StandardScaler().fit(raw[:n].reshape(-1,20))
    data=torch.from_numpy(scale.transform(raw.reshape(-1,20)).reshape(raw.shape)).float()
    x,v=data[:n],data[n:]
    if sec==60:
        assert torch.equal(x,orig_x) and torch.equal(v,orig_v)
    model=train(x,y,v,seed,'focal',return_model=True)
    arr=evaluate(model,v,'all')
    if sec==60:
        prev=pd.read_csv(OLD/'results/endpoints.csv.gz',float_precision='round_trip')
        r=prev[(prev.case==case)&(prev.seed==seed)]
        np.testing.assert_allclose(arr[0],r.original,atol=1e-6)
    mixed=train(x,y,v,seed,'focal',return_model=True,epoch_transform=shuffle)
    mean=train(flat(x),y,flat(v),seed,'focal',return_model=True)
    mixed_pred=evaluate(mixed,v,'all')
    methods=dict(original=arr[0],reverse=predict(model,v.flip(1)),perm120=arr,
        last24=evaluate(model,v,'last'),symmetric=arr.mean(0),constant=predict(model,flat(v)),
        train_shuffle=mixed_pred[0],train_symmetric=mixed_pred.mean(0),train_mean=predict(mean,flat(v)))
    if sec!=60:
        methods.update(within=evaluate(model,v,'within'),minute_mean=predict(model,flat(v,5)))
    out=FOLDER/'predictions'/f'{case}_{sec}_{seed}.npz'
    np.savez_compressed(out,**methods)
    print(case,sec,seed,flush=True)


def run():
    (FOLDER/'predictions').mkdir(exist_ok=True,parents=True)
    jobs=[(c,h,s) for h in RES for c in reversed(CASES) for s in SEEDS]
    with ProcessPoolExecutor(max_workers=6) as pool:
        list(pool.map(job,jobs))


if __name__=='__main__':
    run()
