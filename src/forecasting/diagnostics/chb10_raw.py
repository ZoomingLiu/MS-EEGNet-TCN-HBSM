import numpy as np
import pandas as pd
from scipy.signal import periodogram
from .chb10_signals import (ROOT,SOURCE,CACHE,DEST,load_reference,ONSETS,NAMES,LEADS,LAYOUTS,
                            RUN,cohort,read,digest,power,select,BANDS)
from preprocessing.record_shift_audit import digital_edf, calibrate


def process():
    ref=load_reference()
    recs,names=cohort()
    audit=read(CACHE/'results.json')
    assert digest(CACHE/'quality.npz')==audit['quality_hash']
    ids=LAYOUTS[4]
    assert [names[i] for i in ids]==LEADS
    with np.load(RUN/'data/chb10.npz') as data:
        val=data['common'] & ~data['train']
        x=data['x'][val,-5:]
        np.testing.assert_array_equal(data['local'][val],ref.local)
        np.testing.assert_array_equal(data['record'][val],ref.record)
    rows,signals,psds=[],{},[]
    timeline=[]
    for rid,onset in ONSETS.items():
        r=next(i for i in recs if i['id']==rid)
        assert [e['onset_local'] for e in read(SOURCE/'events.json') if e['record']==rid]==[onset]
        path=ROOT/'data'/r['source']
        assert digest(path)==r['sha256']
        dig,sc,_,_=digital_edf(path,[r['picks'][i] for i in ids])
        raw=calibrate(dig,sc)
        with np.load(CACHE/'quality.npz') as q:
            flags=q[rid][ids].any(0)
        ph=r['phase']
        logs=power(raw,ph,flags)
        sub=ref[ref.record==rid]
        ends=((sub.local.to_numpy()*256-ph)/1280).astype(int)
        assert np.all(ends*1280+ph==sub.local.to_numpy()*256)
        idx=ends[:,None]+np.arange(-60,0)
        rebuilt=np.nanmean(logs[idx].reshape(-1,5,12,20),2)
        np.testing.assert_array_equal(rebuilt,x[sub.index])
        print(rid,len(sub),'verified')
        for i,e in zip(sub.index,ends):
            entry=ref.loc[i]
            timeline.append(dict(record=rid,t=entry.local,lead=(onset-entry.local)/60,
                score=entry.score,power=entry.power,**dict(zip(NAMES,x[i].reshape(5,4,5).mean((0,1))*10/np.log(10)))))
        for k in [45,25,15,0]:
            ix=select(rid,k)
            blocks=np.unique(idx[sub.index.get_indexer(ix)])
            start=ph/256+5*blocks.min()
            stop=ph/256+5*blocks.max()+5
            valid=blocks[np.isfinite(logs[blocks,0])]
            samples=ph+1280*valid[:,None]+np.arange(1280)
            v=raw[:,samples]
            f,psd=periodogram(v,fs=256,window=np.hanning(1280),axis=-1)
            median=np.median(psd,axis=1)
            perband=x[ix].reshape(len(ix),5,4,5).mean((0,1))*10/np.log(10)
            for j,lead in enumerate(LEADS):
                peak=(f>=4)&(f<=13)
                rows.append(dict(record=rid,lead_min=k,channel=lead,start_s=start,stop_s=stop,
                    blocks=len(blocks),valid=len(valid),score=ref.loc[ix].score.mean(),
                    rms=np.median(v[j].std(1)),p2p=np.median(np.ptp(v[j],axis=1)),
                    p2p_max=np.ptp(v[j],axis=1).max(),rail=np.isin(dig[j,samples],[sc['dmin'][j],sc['dmax'][j]]).sum(),
                    peak4_13=f[peak][median[j,peak].argmax()],
                    line60=10*np.log10(median[j,(f>=59)&(f<=61)].sum()*.2),
                    hf=10*np.log10(median[j,(f>=45)&(f<55)].sum()*.2),
                    **dict(zip(NAMES,perband[j]))))
                psds.append(pd.DataFrame(dict(record=rid,lead_min=k,channel=lead,hz=f,psd=median[j])))
            # Fixed ten-second excerpt near the center of the input span.
            mid=int((start+stop)/2)
            signals[rid,k]=(mid,raw[:,(mid-5)*256:(mid+5)*256])
    tab=pd.DataFrame(rows)
    tab.to_csv(DEST/'bands.csv',index=False)
    ts=pd.DataFrame(timeline)
    ts.to_csv(DEST/'timeline.csv',index=False)
    spectra=pd.concat(psds)
    spectra.to_csv(DEST/'spectra.csv.gz',index=False)
    print(tab[['record','lead_min','channel','start_s','stop_s','blocks','valid','rms','p2p_max','rail','peak4_13','line60','hf']+NAMES].round(1).to_string(index=False))
    return ts,signals,spectra




def plots(ts,signals,spectra):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'Microsoft YaHei','axes.unicode_minus':False,
                         'axes.spines.top':False,'axes.spines.right':False,'font.size':10})
    colors={45:'#b64722',25:'#156b8c',15:'#756997',0:'#00795c'}
    fig,axes=plt.subplots(3,2,figsize=(13,8),layout='constrained',height_ratios=[1,1.25,1.3])
    for j,r in enumerate(ONSETS):
        d=ts[ts.record==r]
        ax=axes[0,j]
        ax.set_title(r+'   |   预测分数',loc='left',fontweight='bold')
        ax.plot(d.lead,d.score,color='#123867',lw=2,label='Focal TCN')
        ax.plot(d.lead,d.power,color='#918a83',lw=1.3,label='功率回归')
        ax.set_ylim(-.02,1.06)
        ax.legend(frameon=False,ncol=2,loc='upper left' if j==0 else 'lower left',fontsize=8)
        axes[1,j].set_title('模型输入   |   四导联平均对数功率 (dB)',loc='left')
        for key,c in zip(NAMES,['#283b64','#b64722','#756997','#00795c','#bf8417']):
            axes[1,j].plot(d.lead,d[key],label=key,lw=1.5,color=c)
        axes[1,j].set_ylim(-2,43)
        axes[1,j].legend(frameon=False,ncol=5,fontsize=8,loc='lower left' if j else 'upper left')
        for a in axes[:2,j]:
            a.set_xlim(63,0)
            a.set_xticks(np.arange(0,61,5))
            a.grid(alpha=.15)
            for k,c in colors.items():
                a.axvspan(k,k+5,color=c,alpha=.1)
        axes[1,j].set_xlabel('距发作起点（分钟）')
        a=axes[2,j]
        a.set_title('原始 EEG   |   各导联中位功率谱的平均值',loc='left')
        for k,c in colors.items():
            ps=spectra[(spectra.record==r)&(spectra.lead_min==k)].groupby('hz').psd.mean()
            a.plot(ps.index,10*np.log10(ps),lw=1.25,color=c,label=f'提前 {k}–{k+5} 分钟')
        a.set(xlim=(.5,55),ylim=(-24,39),xlabel='Hz',ylabel='dB re 1 μV²/Hz')
        a.legend(frameon=False,ncol=2,fontsize=8)
        a.grid(alpha=.18)
    fig.savefig(DEST/'overview.png',dpi=155)
    plt.close(fig)
    fig,axes=plt.subplots(3,2,figsize=(13,8),layout='constrained')
    for j,r in enumerate(ONSETS):
        for i,k in enumerate([45,25,0]):
            a=axes[i,j]
            mid,v=signals[r,k]
            for h,trace in enumerate(v):
                a.plot(np.arange(len(trace))/256,trace-h*600,lw=.52,color=colors[k])
            a.set_yticks(-600*np.arange(4),LEADS)
            a.set(xlim=(0,10),ylim=(-2310,510))
            a.plot([9.83,9.83],[160,360],color='black',lw=2)
            a.set_title(f'{r}   |   提前 {k}–{k+5} 分钟预测的输入片段   |   EDF {mid-5}–{mid+5} s',fontsize=10,loc='left')
            a.grid(axis='x',alpha=.18)
            if i==2: a.set_xlabel('片段时间（秒）')
    fig.suptitle('原始双极导联波形   ·   未滤波   ·   黑色标尺 200 μV   ·   导联间偏移 600 μV',fontsize=13)
    fig.savefig(DEST/'waveforms.png',dpi=155)
    plt.close(fig)

if __name__=='__main__':
    DEST.mkdir(exist_ok=True)
    plots(*process())
