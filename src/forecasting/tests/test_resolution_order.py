import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score,average_precision_score
from forecasting.temporal.resolution_order import orders,RES,torch,flat,shuffle
from forecasting.temporal.resolution_data import aggregate
from forecasting.temporal.resolution_summary import measure


def test_orders():
    for h in RES:
        n=300//h
        for kind in ('all','last','within'):
            if n==5 and kind=='within':
                continue
            seq=orders(n,kind)
            assert len(seq)==len(set(seq))==(24 if kind=='last' else 32 if h==30 and kind=='within' else 120)
            assert seq[0]==tuple(range(n))
            for p in seq:
                assert sorted(p)==list(range(n))
                if kind=='last':
                    assert p[-1]==n-1
                if kind=='within':
                    np.testing.assert_array_equal(np.array(p)//(n//5),np.arange(n)//(n//5))


def test_resolution():
    a=np.arange(60*20).reshape(1,60,20).astype(np.float32)
    for h in RES:
        n=300//h
        x=aggregate(a,h)
        assert x.shape==(1,n,20)
        np.testing.assert_allclose(x.mean(1),a.mean(1))
        t=torch.from_numpy(x)
        assert torch.equal(flat(t,5)[:,::n//5],torch.from_numpy(aggregate(a,60)))
        assert torch.equal(shuffle(t,42,0).sort(1).values,t)
    a[:,3:6]=np.nan
    np.testing.assert_allclose(aggregate(a,15)[0,1],np.nanmean(a[0,:12],0))
    np.testing.assert_allclose(aggregate(a,30)[0,0],a[0,:3].mean(0))
    np.testing.assert_allclose(aggregate(a,5)[0,4],np.nanmean(a[0,:12],0))


def test_metrics():
    y=np.array([0,1,0,1,0])
    p=np.array([[.1,.3,.3,.4,.2],[.6,.6,.3,.2,.2]])
    out=measure(p,y)
    for k,fn in [('auc',roc_auc_score),('ap',average_precision_score)]:
        np.testing.assert_allclose(out[k],np.mean([fn(y,row) for row in p]))

def test_minute_training_control():
    from forecasting.temporal.resolution_matched import inside
    x=torch.arange(4*60*20).reshape(4,60,20).float()
    y=inside(x,17,0)
    assert (y.diff(dim=2)==1).all()
    assert torch.equal(y.reshape(4,5,12,20).sort(2).values,x.reshape(4,5,12,20))
    assert not torch.equal(x,y)
