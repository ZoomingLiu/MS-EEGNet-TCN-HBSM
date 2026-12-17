import numpy as np
import pandas as pd
from forecasting.four_channel.joined_compare import sampling
from forecasting.four_channel.joined_four import assemble


def test_sampling_preserves_case_record_and_label():
    df=pd.DataFrame(dict(record=['a']*5+['b']*2,local=[0,30,60,300,330,0,30],y=[0,1,0,0,0,0,0]))
    ids=sampling(df)
    np.testing.assert_array_equal(ids,[2,1,2,4,4,6,6])


def test_gap_keeps_real_clock_and_respects_cut():
    r=dict(id='b',start=1807,end=5407,n_samples=3600*256,phase=3*256,
           flat_blocks=[],oob_blocks=[],warm_blocks=[0])
    a=dict(id='a',start=0,end=1800,phase=0)
    logs={'a':np.ones((360,20)), 'b':np.full((719,20),3.)}
    logs['b'][0]=np.nan
    d=assemble(r,a,logs,[],[])
    i=np.flatnonzero(d['t']==2400)[0]
    assert d['borrow'][i]
    np.testing.assert_allclose(d['x'][i,:5],1)
    np.testing.assert_allclose(d['x'][i,5:],3)
    assert not assemble(r,None,logs,[],[])['borrow'].any()
    assert not assemble(r,dict(a,end=1790),logs,[],[])['borrow'].any()
