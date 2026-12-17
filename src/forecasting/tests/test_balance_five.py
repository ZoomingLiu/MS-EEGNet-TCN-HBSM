from forecasting.four_channel.balance_five import sample
import torch


def test_hard_negatives_and_same_positives():
    pos = torch.arange(4)
    neg = torch.arange(4,40)
    a = sample(pos,neg,10,42,3)
    b = sample(pos,neg,10,42,3,torch.arange(36))
    assert torch.equal(a[a<4].sort().values,b[b<4].sort().values)
    assert len(b)==40 and len(b[b<4])==10
    assert set(range(25,40)) <= set(b.tolist())
    assert len(b[b>=4].unique())==30
    assert torch.equal(b,sample(pos,neg,10,42,3,torch.arange(36)))


def test_ratio_cycles_and_no_validation_ids():
    pos = torch.tensor([3,7])
    neg = torch.tensor([0,1,2,4,5,6,8,9,10,11,12,13,14,15,16,17,18,19,20,21])
    for ratio in (1,3,5,10):
        count = round(22/(1+ratio))
        draws = sample(pos,neg,count,17,0)
        assert len(draws)==22 and set(draws.tolist()) <= set(range(22))
        assert torch.isin(draws,pos).sum()==count
        assert abs(int((draws==3).sum())-int((draws==7).sum()))<=1
