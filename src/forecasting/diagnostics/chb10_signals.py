"""Matched endpoint interventions and EDF checks for chb10."""
import numpy as np
import pandas as pd
import torch
from math import comb
from scipy.special import expit
from .record_controls import predictors, OUT, RUN
from preprocessing.channel_audit import ROOT,SOURCE,OUT as CACHE,cohort,read,LAYOUTS,digest
from forecasting.four_channel.four_power import power,BANDS
from forecasting.four_channel.balance_five import load_case

from eeg_pipeline.chbmit_paths import EEG_SIGNALS as DEST
NAMES=['delta','theta','alpha','beta','gamma']
LEADS=['F7-T7','T7-P7','F8-T8','T8-P8']
ONSETS={'chb10_31':3801,'chb10_38':4618}
def load_reference():
    ref=pd.read_csv(OUT/'results/chb10_logits.csv',float_precision='round_trip')
    ref['score']=expit(ref[['focal_17','focal_42','focal_73']]).mean(axis=1)
    return ref


def select(r,k,ref):
    lead=(ONSETS[r]-ref.local)/60
    return ref.index[(ref.record==r)&(lead>k)&(lead<=k+5)].to_numpy()


def attribution(fn,x,idx,ref,axis):
    # All combinations of target and reference endpoints, no arbitrary alignment.
    target=np.repeat(x[idx],len(ref),axis=0)
    baseline=np.tile(x[ref],(len(idx),1,1))
    diff=target-baseline
    if axis=='scale':
        # Here inputs are raw log powers, not z-scores.
        level=np.repeat(diff.mean((1,2),keepdims=True),5,axis=1)
        level=np.broadcast_to(level,diff.shape)
        parts=[level,diff-level]
    elif axis=='time':
        mean=np.broadcast_to(diff.mean(1,keepdims=True),diff.shape)
        parts=[mean,diff-mean]
    else:
        cols=np.arange(20)%5 if axis=='band' else np.arange(20)//5
        parts=[diff*(cols==j) for j in range(cols.max()+1)]
    n=len(parts)
    subsets=np.arange(2**n)
    mixed=np.stack([baseline+sum((parts[j] for j in range(n) if m&(1<<j)),start=0) for m in subsets])
    pred=expit(fn(mixed.reshape(-1,5,20))).reshape(2**n,-1).mean(1)
    vals=[]
    for j in range(n):
        bit=1<<j
        phi=sum((pred[m+bit]-pred[m])/(n*comb(n-1,int(m).bit_count())) for m in subsets if not m&bit)
        vals.append((phi,pred[-1-bit],pred[bit]))
    np.testing.assert_allclose(sum(v[0] for v in vals),pred[-1]-pred[0],atol=1e-6)
    return pred[0],pred[-1],vals


def explain():
    ref=load_reference()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with np.load(RUN/'data/chb10.npz') as f:
        x=f['x'][f['common'],-5:]
        train=f['train'][f['common']]
    from sklearn.preprocessing import StandardScaler
    scaler=StandardScaler().fit(x[train].reshape(-1,20))
    raw=x[~train]
    rows,orders=[],[]
    for run,inp,fn in predictors('chb10',ref):
        def predict(q):
            if run=='power':
                return fn(q)
            return fn(scaler.transform(q.reshape(-1,20)).reshape(q.shape))
        np.testing.assert_allclose(predict(raw),fn(inp),atol=1e-5)
        from itertools import permutations
        for r in ONSETS:
            ids=ref.index[ref.record==r].to_numpy()
            windows=raw[ids]
            constant=np.repeat(windows.mean(axis=1,keepdims=True),5,axis=1)
            shuffled=np.stack([expit(predict(windows[:,perm,:])) for perm in permutations(range(5))])
            fixed=expit(predict(constant))
            for j,i in enumerate(ids):
                orders.append(dict(record=r,run=run,local=ref.local[i],lead=(ONSETS[r]-ref.local[i])/60,
                    original=shuffled[0,j],constant=fixed[j],
                    permuted=shuffled[:,j].mean(),minimum=shuffled[:,j].min(),maximum=shuffled[:,j].max()))
        for r,k,base in [('chb10_38',45,25),('chb10_38',0,25),('chb10_31',0,25),
                         ('chb10_38',45,15),('chb10_38',0,15),('chb10_31',0,15)]:
            for axis,labels in [('band',NAMES),('lead',LEADS),('scale',['global','shape']),('time',['mean','trend'])]:
                a,b,vals=attribution(predict,raw,select(r,k,ref),select(r,base,ref),axis)
                for label,(phi,remove,add) in zip(labels,vals):
                    rows.append(dict(record=r,lead=k,base=base,run=run,axis=axis,feature=label,
                                     low=a,high=b,contribution=phi,replace=remove,alone=add))
        print(run,flush=True)
    pd.DataFrame(orders).to_csv(DEST/'order.csv',index=False)
    df=pd.DataFrame(rows)
    df.to_csv(DEST/'interventions.csv',index=False)
    print(df[df.run!='power'].groupby(['record','lead','base','feature']).contribution.mean().unstack().round(3).to_string())


if __name__=='__main__':
    DEST.mkdir(exist_ok=True)
    explain()
