"""Aggregate exact validation metrics without treating permutations as observations."""
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score,average_precision_score
from .resolution_order import BASE,FOLDER,OLD,RES,CASES,SEEDS,load_case


def measure(pred,y):
    y=np.asarray(y,bool)
    p=np.atleast_2d(pred)
    assert np.isfinite(p).all() and p.min()>=0 and p.max()<=1
    ranks=rankdata(p,axis=1)
    a,b=y.sum(),(~y).sum()
    auc=(ranks[:,y].sum(1)-a*(a+1)/2)/(a*b)
    ap=[]
    for row in p:
        pos=-row[y]
        hits=np.searchsorted(np.sort(pos),pos,side='right')
        total=np.searchsorted(np.sort(-row),pos,side='right')
        ap.append((hits/total).mean())
    return dict(auc=auc.mean(),ap=np.mean(ap),brier=np.square(p-y).mean(),risk=p.mean())


def win(pred,mask,neg):
    if not neg.any():
        return np.nan
    return np.mean([(np.searchsorted(z,p[mask],side='left')+np.searchsorted(z,p[mask],side='right')).mean()/(2*len(z))
                    for p in pred for z in [np.sort(p[neg])]])


def summary():
    rows,events,coverage,checks=[],[],[],[]
    old=pd.read_csv(OLD/'results/by_seed.csv').set_index(['case','seed','mode'])
    for c in CASES:
        _,y,_,d=load_case(c)
        with np.load(BASE/'data'/f'{c}.npz') as f:
            good=np.isfinite(f['blocks'][:,:,0])
        valid=good[len(y):]
        clean=valid.all(1)
        target=d.y.to_numpy()
        masks={}
        for eid,g in d[d.y==1].groupby('event'):
            pos=d.event.eq(eid).to_numpy()
            early=((d.record==g.record.iloc[0]) & (d.y==0) & (d.local>=300) &
                   (d.local<=g.local.min()-300)).to_numpy()
            masks[eid]=pos,early
        assert sum(a.sum() for a,b in masks.values())==target.sum()
        for h in RES:
            missing=~good.reshape(len(good),300//h,h//5).any(2)
            coverage.append(dict(case=c,seconds=h,train=len(y),validation=len(d),positive=target.sum(),
                clean=clean.sum(),clean_positive=target[clean].sum(),train_empty=missing[:len(y)].sum(),
                val_empty=missing[len(y):].sum(),val_bins=missing[len(y):].size))
            for seed in SEEDS:
                fpath=FOLDER/f'{c}_{h}_{seed}.npz'
                if not fpath.exists():
                    fpath=FOLDER/'predictions'/fpath.name
                with np.load(fpath) as f:
                    ref=f['original']
                    for mode in f.files:
                        p=np.atleast_2d(f[mode])
                        tag=dict(case=c,seed=seed,seconds=h,mode=mode)
                        assert len(p)=={'perm120':120,'within':32 if h==30 else 120,'last24':24}.get(mode,1)
                        if len(p)>1:
                            np.testing.assert_allclose(p[0],ref,atol=1e-7)
                        for scope,idx in [('all',np.ones(len(d),bool)),('clean',clean)]:
                            q=p[:,idx]
                            t=target[idx]
                            metrics=measure(q,t)
                            if scope=='all' and h==60:
                                prior=old.loc[(c,seed,mode),['auc','ap','brier']]
                                np.testing.assert_allclose([metrics[k] for k in prior.index],prior,atol=1e-6)
                            rows.append(dict(**tag,scope=scope,**metrics,mad=np.abs(q-ref[idx]).mean(),
                                pos_mad=np.abs(q[:,t==1]-ref[idx][t==1]).mean()))
                        for eid,(pos,early) in masks.items():
                            events.append(dict(**tag,event=eid,n=int(pos.sum()),
                                win=win(p,pos,target==0),early_win=win(p,pos,early),score=p[:,pos].mean()))
                        if mode in ('original','perm120','within'):
                            sample=p[-1]
                            verify=measure(sample,target)
                            np.testing.assert_allclose([verify['auc'],verify['ap']],
                                [roc_auc_score(target,sample),average_precision_score(target,sample)],atol=1e-10)
                            checks.append(1)
    df=pd.DataFrame(rows)
    df.to_csv(FOLDER/'runs.csv',index=False)
    pd.DataFrame(coverage).to_csv(FOLDER/'coverage.csv',index=False)
    ev=pd.DataFrame(events).groupby(['seconds','mode','event'])[['win','early_win','score','n']].mean()
    ev.to_csv(FOLDER/'events.csv')
    fields=['auc','ap','brier','risk','mad','pos_mad']
    bycase=df.groupby(['scope','seconds','mode','case'])[fields].mean()
    bycase.to_csv(FOLDER/'cases.csv')
    macro=bycase.groupby(['scope','seconds','mode']).mean()
    macro.to_csv(FOLDER/'macro.csv')
    plot(macro.loc['all'],ev)
    print('checked',len(checks))
    print(macro.loc['all'].round(5).to_string())
    print(macro.loc['clean'].auc.unstack().round(4))
    for mode in ['original','perm120','within','constant','train_mean','train_shuffle']:
        print(mode,ev.xs(mode,level='mode').win.unstack(0).round(4).to_string())


def plot(macro,events):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'Microsoft YaHei','axes.unicode_minus':False,
                         'axes.spines.top':False,'axes.spines.right':False,'font.size':10})
    fig,ax=plt.subplots(1,3,figsize=(14.5,4.7),layout='constrained')
    order=[60,30,15,5]
    for a,metric,title in zip(ax[:2],['auc','brier'],['ROC AUC  ↑','Brier  ↓']):
        for mode,label,color,marker in [('original','原序','#163754','o'),('perm120','全窗乱序','#C5522F','s'),
                                        ('constant','只留均值','#007E72','^'),('train_shuffle','打乱训练','#836CB4','D')]:
            values=macro[metric].unstack()[mode].loc[order]
            a.plot(range(4),values,label=label,color=color,marker=marker,lw=1.7,ms=5)
        a.set_xticks(range(4),['60 s','30 s','15 s','5 s'])
        a.set_title(title,loc='left',fontweight='bold')
        a.grid(axis='y',alpha=.18)
        a.set_xlabel('每步聚合时长')
        a.margins(y=.14)
    ax[0].legend(frameon=False,loc='best',fontsize=8)
    vals=events.win.unstack('mode')
    delta=(vals.original-vals.perm120).unstack(0)[order]
    a=ax[2]
    lim=max(abs(delta.to_numpy()).max(),.01)
    a.imshow(delta,aspect='auto',cmap='RdBu',vmin=-lim,vmax=lim)
    for i,j in np.ndindex(delta.shape):
        v=delta.iloc[i,j]
        a.text(j,i,f'{v:+.3f}',ha='center',va='center',fontsize=9,
               color='white' if abs(v)>.58*lim else '#152839')
    a.set_xticks(range(4),['60 s','30 s','15 s','5 s'])
    a.set_yticks(range(7),[e.split('/')[1].split('#')[0] for e in delta.index])
    a.set_title('逐发作胜率差   原序 − 全窗乱序',loc='left',fontweight='bold')
    a.set_xlabel('正值表示原序更好')
    fig.savefig(BASE/'comparison.png',dpi=150)
    plt.close(fig)


if __name__=='__main__':
    summary()
