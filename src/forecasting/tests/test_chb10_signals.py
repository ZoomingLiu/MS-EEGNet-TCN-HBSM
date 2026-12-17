import numpy as np
from scipy.special import expit
from forecasting.diagnostics.chb10_signals import attribution


def test_attribution_localizes_and_reconstructs():
    x=np.zeros((4,5,20))
    x[:2,:,6]=2
    def predict(q):
        return q[:,:,6].mean(1)
    for axis,index in [('band',1),('lead',1),('time',0)]:
        low,high,values=attribution(predict,x,[0,1],[2,3],axis)
        np.testing.assert_allclose([low,high],[.5,expit(2)])
        assert values[index][1]==low and values[index][2]==high
        np.testing.assert_allclose(values[index][0],high-low)
    low,high,values=attribution(predict,x,[0,1],[2,3],'scale')
    np.testing.assert_allclose(sum(t[0] for t in values),high-low)
