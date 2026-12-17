"""Post-hoc attribution using stored validation outputs only."""
from eeg_pipeline.chbmit_paths import CLASS_BALANCE, ERROR_ANALYSIS as OUT
import numpy as np
import pandas as pd
from scipy.special import expit

SOURCE=CLASS_BALANCE/'results'


def audit():
    rows,events=[],[]
    ref=pd.read_csv(SOURCE/'by_case.csv').set_index(['case','mode'])
    for file in sorted(SOURCE.glob('chb*_logits.csv')):
        case=file.name.split('_')[0]
        df=pd.read_csv(file,float_precision='round_trip')
        y=df.y.to_numpy()
        assert df.loc[y==1,'event'].notna().all()
        pos,neg=np.flatnonzero(y),np.flatnonzero(y==0)
        rec=df.record.to_numpy()
        same=rec[pos,None]==rec[None,neg]
        t=df.t.to_numpy()
        local=df.local.to_numpy()
        strict=same & (local[pos,None]>=300) & (local[None,neg]>=300) & (t[pos,None]-t[None,neg]>=300)
        # Time-only negative control: ordering by elapsed EDF time.
        delta_t=local[pos,None]-local[None,neg]
        timewin=(delta_t>0)+.5*(delta_t==0)
        aligned=(~same)&(np.abs(delta_t)<=15)
        # Compare identical control EDFs, weighting each file equally per positive.
        weights=[]
        for j in range(len(pos)):
            row=[]
            for rid in np.unique(rec[neg][aligned[j]]):
                pool=rec[neg]==rid
                row.append((np.flatnonzero(pool),np.flatnonzero(pool & aligned[j])))
            assert row
            weights.append(row)
        print(case,aligned.any(1).sum(),len(pos),"time only",timewin.mean(),timewin[same].mean())
        for col in ['prior','power']+[f'{m}_{s}' for m in ('bce','focal') for s in (17,42,73)]:
            mode=col.split('_')[0]
            p=df[col].to_numpy()
            if '_' in col:
                p=expit(p)
            win=(p[pos,None]>p[None,neg])+.5*(p[pos,None]==p[None,neg])
            err=(p-y)**2
            bias=(p.mean()-y.mean())**2
            cov=2*np.mean((p-p.mean())*(y-y.mean()))
            np.testing.assert_allclose(err.mean(),y.var()+bias+p.var()-cov)
            means=pd.Series(p[neg]).groupby(rec[neg]).transform('mean').to_numpy()
            level=np.sum(means**2)/len(y)
            fluct=np.sum((p[neg]-means)**2)/len(y)
            np.testing.assert_allclose(level+fluct,err[neg].sum()/len(y))
            supported=aligned.any(1)
            matched=(win*aligned).sum(1)[supported]/aligned.sum(1)[supported]
            fixed=np.mean([np.mean([[win[j,a].mean(),win[j,b].mean()] for a,b in row],axis=0)
                           for j,row in enumerate(weights)],axis=0)
            rows.append(dict(fixed_all=fixed[0],fixed_time=fixed[1],nmatched=supported.sum(),matched=matched.mean(),
                             comparator=win[supported].mean(),time_auc=timewin.mean(),time_within=timewin[same].mean(),level=level,fluct=fluct,case=case,model=mode,run=col,auc=win.mean(),same_frac=same.mean(),
                within=win[same].mean(),cross=win[~same].mean(),brier=err.mean(),
                neg=err[neg].sum()/len(y),pos=err[pos].sum()/len(y),bias=bias,
                variance=p.var(),twocov=cov,negmean=p[neg].mean(),posmean=p[pos].mean()))
            for record in np.unique(rec[pos]):
                ix=rec[pos]==record
                valid=strict[ix]
                events.append(dict(case=case,record=record,model=mode,run=col,npos=ix.sum(),
                    nneg=(rec[neg]==record).sum(),allneg=win[ix].mean(),within=win[ix][same[ix]].mean(),
                    strict_pairs=valid.sum(),strict=win[ix][valid].mean() if valid.any() else np.nan))
    OUT.mkdir(exist_ok=True)
    df=pd.DataFrame(rows).groupby(['case','model']).mean(numeric_only=True)
    for key,r in df.iterrows():
        np.testing.assert_allclose([r.auc,r.brier],ref.loc[key,['auc','brier']].values)
    ev=pd.DataFrame(events).groupby(['case','record','model']).mean(numeric_only=True)
    df.to_csv(OUT/'cases.csv')
    ev.to_csv(OUT/'events.csv')
    delta=df.xs('focal',level=1)-df.xs('power',level=1)
    loo=pd.DataFrame({c:delta.drop(c).mean() for c in delta.index}).T
    loo.index.name='omitted_case'
    loo.to_csv(OUT/'leave_one_out.csv')
    print(loo[['auc','brier']])
    print(delta[['neg','pos','level','fluct']])
    print(df.groupby('model').mean().round(5).to_string())
    print(df[['same_frac','within','cross','neg','pos']].round(5).to_string())
    print(ev.loc[(slice(None),slice(None),['power','focal']),:].round(4).to_string())
    print(ev.groupby('model').mean().round(4))
    print((df.loc[(slice(None),'focal'),:].droplevel(1)-df.loc[(slice(None),'power'),:].droplevel(1)).round(4).to_string())


if __name__=='__main__':
    audit()
