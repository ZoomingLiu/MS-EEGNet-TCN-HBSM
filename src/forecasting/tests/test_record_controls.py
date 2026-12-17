import numpy as np
from forecasting.diagnostics.record_controls import center,match,win


def test_match_tolerance_and_ties():
    local=np.array([300,330,390,315,345])
    a,b=match(local,np.arange(3),np.array([3,4]))
    np.testing.assert_array_equal(a,[0,1])
    np.testing.assert_array_equal(b,[3,3])
    np.testing.assert_array_equal(win(np.array([1.,2.,3.]),2.),[0.,.5,1.])


def test_background_shift_only():
    x=np.random.default_rng(123).normal(size=(4,5,20))
    a,b,c,d=([0],[1],[2],[3])
    u,w=center(x,a,b,c,d)
    np.testing.assert_allclose(np.diff(u,axis=1),np.diff(x[b],axis=1))
    np.testing.assert_allclose(u-w,(x[b]-x[a].mean((0,1)))-(x[d]-x[c].mean((0,1))))
    np.testing.assert_allclose(u+w,x[b]+x[d])
