import numpy as np
from forecasting.temporal.temporal_order import torch,flat,shuffle,event_score,ORDERS,LAST
from sklearn.metrics import roc_auc_score


def test_permutation_preserves_synchronous_features_and_rng():
    x=torch.arange(8*5*20).reshape(8,5,20).float()
    state=torch.get_rng_state()
    y=shuffle(x,17,1)
    assert torch.equal(state,torch.get_rng_state())
    assert torch.equal(y.sort(dim=1).values,x)
    assert (y.diff(dim=2)==1).all()
    assert torch.equal(y,shuffle(x,17,1))
    assert not torch.equal(y,shuffle(x,17,2))
    assert len(set(ORDERS))==120 and len(LAST)==24
    assert all(ORDERS[i][-1]==4 for i in LAST)
    assert ORDERS[0]==tuple(range(5)) and ORDERS[-1]==tuple(reversed(range(5)))


def test_mean_and_ties():
    x=torch.arange(100).reshape(1,5,20).float()
    assert (flat(x)==x[:,2:3]).all()
    p=np.array([.2,.2,.4,.8,.6])
    y=np.array([1,0,1,1,0])
    np.testing.assert_allclose(event_score(p,y==1,y==0),roc_auc_score(y,p))
    assert np.isnan(event_score(p,y==1,y<0))
