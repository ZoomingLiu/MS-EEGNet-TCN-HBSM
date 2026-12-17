import numpy as np
from preprocessing.channel_audit import visible
from preprocessing.channel_coverage import passes
from preprocessing.forecast_masked import accepted, mask_metrics


def test_reference():
    rng = np.random.default_rng(17)
    for length in [60,120,180]:
        x = rng.random((400,length)) > rng.uniform(0,.15,(400,1))
        np.testing.assert_array_equal(passes(x), [accepted(mask_metrics(m)) for m in x])
        assert passes(x[:0]).size == 0


def test_independent_reset():
    bad = np.zeros((2,180),bool)
    bad[0,24] = bad[1,26] = True
    valid = visible(bad,np.zeros(2,bool),512)
    assert passes(valid).all()
    assert not passes(visible(bad.any(0),np.bool_(False),512))
    assert not visible(bad,np.zeros(2,bool),511)[:,0].any()
    assert not visible(bad,np.ones(2,bool),512)[:,0].any()
