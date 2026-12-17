"""Rebuild four-channel causal power histories on the frozen development grid."""
import numpy as np
from scipy.signal import butter, sosfilt
from preprocessing.channel_audit import ROOT, OUT, SOURCE, cohort, digest, read, visible, record_grid, LAYOUTS
from preprocessing.channel_coverage import passes
from forecasting.features import BANDS

from eeg_pipeline.chbmit_paths import FOUR_CHANNEL as DEST


def power(x, phase, flags):
    bad = flags[1:]
    valid = visible(bad, flags[0], phase)
    starts = np.flatnonzero(np.diff(np.r_[False, ~bad, False].astype(int))).reshape(-1,2)
    logs = np.full((len(bad),20), np.nan, dtype=np.float32)
    sos = butter(4,[.5,45],btype='bandpass',fs=256,output='sos')
    hann = np.hanning(1280)
    freq = np.fft.rfftfreq(1280,1/256)
    for a,b in starts:
        left = phase+a*1280
        reset = 0 if a==0 and not flags[0] else left
        y = sosfilt(sos,x[:,reset:phase+b*1280],axis=1)[:,left-reset:]
        z = y.reshape(4,-1,1280).transpose(1,0,2)
        spec = abs(np.fft.rfft((z-z.mean(-1,keepdims=True))*hann,axis=-1))**2
        spec *= 2/(1280*np.dot(hann,hann))
        bands = [spec[...,(freq>=lo)&(freq<hi)].sum(-1) for lo,hi in BANDS]
        logs[a:b] = np.log(np.maximum(np.stack(bands,-1),1e-12)).reshape(-1,20)
    logs[~valid] = np.nan
    return logs


def prepare():
    from preprocessing.record_shift_audit import digital_edf, calibrate
    audit = read(OUT/'results.json')
    for name,h in audit['hashes'].items():
        assert digest(SOURCE/name)==h
    assert digest(OUT/'quality.npz')==audit['quality_hash']
    plan = audit['histories']['15']['joint_4']
    records,names = cohort()
    ids = LAYOUTS[4]
    assert [names[j] for j in ids]==audit['layouts']['4']
    events = read(SOURCE/'events.json')
    with np.load(OUT/'quality.npz') as cache:
        for case in plan['paired']:
            split = plan['splits'][case]
            recs = sorted((r for r in records if r['case']==case),key=lambda r:r['start'])
            cut = next(r for r in recs if r['id']==split['last_train_record'])
            ev = [(j,e) for j,e in enumerate(events) if e['case']==case]
            parts = []
            for r in recs:
                train = r['start']<=cut['start']
                if not train:
                    assert r['start']>=cut['end']
                g = record_grid(r,ev,15,15)
                flags = cache[r['id']][ids].any(0)
                valid = visible(flags[1:], flags[0], r['phase'])
                ii = np.flatnonzero(g['masks']['time_only'] & (g['target']>=0))
                idx = ((g['a'][ii]-r['phase'])//1280)[:,None]+np.arange(180)
                keep = passes(valid[idx])
                ii,idx = ii[keep],idx[keep]
                if not len(ii):
                    continue
                path = ROOT/'data'/r['source']
                assert digest(path)==r['sha256']
                dig,scale,_,_ = digital_edf(path,[r['picks'][j] for j in ids])
                logs = power(calibrate(dig,scale),r['phase'],flags)
                x = np.nanmean(logs[idx].reshape(-1,15,12,20),axis=2)
                assert np.isfinite(x).all()
                parts.append(dict(x=x, bg=np.repeat(x[:1,0],len(ii),axis=0),
                    y=g['target'][ii], train=np.full(len(ii),train),
                    record=np.repeat(r['id'],len(ii)), local=g['t'][ii]-r['start'],
                    event=np.array([events[j]['id'] if j>=0 else '' for j in g['event'][ii]])))
            d = {k:np.concatenate([p[k] for p in parts]) for k in parts[0]}
            for train,label in [(True,'train'),(False,'validation')]:
                mask = d['train']==train
                assert sum(d['y'][mask]==0)==split[label+'_negatives']
                assert sum(np.count_nonzero(d['event'][mask]==e['id'])>=10 for _,e in ev)==split[label+'_events']
                print(case,label,mask.sum(),d['y'][mask].sum(),flush=True)
            for _,e in ev:
                if e['id'] in plan['unique_endpoints']:
                    assert np.count_nonzero(d['event']==e['id'])==plan['unique_endpoints'][e['id']]
            np.savez_compressed(DEST/(case+'.npz'),**d, audit=digest(OUT/'results.json'))


if __name__=='__main__':
    prepare()
