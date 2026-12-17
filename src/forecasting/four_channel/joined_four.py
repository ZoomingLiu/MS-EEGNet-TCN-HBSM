"""Four-lead histories aligned to the case clock, with missing blocks across EDF gaps."""
import numpy as np
from .four_power import power, DEST, OUT, ROOT, SOURCE, read, cohort, digest, record_grid, LAYOUTS, passes

from eeg_pipeline.chbmit_paths import EDF_HISTORY as RUN
CASES = ('chb01','chb05','chb09','chb10')


def assemble(r, prev, logs, ev, events, *, return_blocks=False):
    grid = record_grid(r,ev,15,15)
    t = grid['t']
    eligible = grid['masks']['time_only'].copy()
    if prev and 0 <= r['start']-prev['end'] <= 15:
        borrow = (grid['a']<0) & (t-900>=prev['start']+2)
        for _,e in ev:
            borrow &= ~((e['onset']<=t)&(t-900<e['offset']+3600))
        eligible |= borrow
    ii = np.flatnonzero(eligible & (grid['target']>=0))
    windows = np.full((len(ii),180,20),np.nan,np.float32)
    for src in (prev,r):
        if src is None:
            continue
        offset = (t[ii]-900-src['start']-src['phase']/256)/5
        assert np.all(offset==offset.astype(int))
        idx = offset.astype(int)[:,None]+np.arange(180)
        ok = (idx>=0)&(idx<len(logs[src['id']]))
        windows[ok] = logs[src['id']][idx[ok]]
    valid = np.isfinite(windows[:,:,0])
    use = passes(valid)
    if not use.any():
        return None
    common = passes(valid[use,-60:]) & passes(valid[use,-120:])
    x = np.nanmean(windows[use].reshape(-1,15,12,20),2)
    assert np.isfinite(x).all()
    jj = ii[use]
    if return_blocks:
        return windows[use][common,-60:]
    return dict(x=x,common=common,borrow=grid['a'][jj]<0,
                record=np.repeat(r['id'],len(jj)),local=t[jj]-r['start'],t=t[jj],
                y=grid['target'][jj],event=np.array([events[k]['id'] if k>=0 else '' for k in grid['event'][jj]]))


def prepare():
    from preprocessing.record_shift_audit import digital_edf, calibrate
    (RUN/'data').mkdir(exist_ok=True,parents=True)
    audit = read(OUT/'results.json')
    for name,h in audit['hashes'].items():
        assert digest(SOURCE/name)==h
    assert digest(OUT/'quality.npz')==audit['quality_hash']
    records,names = cohort()
    plan = read(DEST/'gap_audit.json')
    events = read(SOURCE/'events.json')
    ids = LAYOUTS[4]
    assert [names[j] for j in ids]==audit['layouts']['4']
    with np.load(OUT/'quality.npz') as cache:
        for case in CASES:
            split = plan[case]['split']
            recs = sorted((r for r in records if r['case']==case),key=lambda r:r['start'])
            cut = next(r for r in recs if r['id']==split['last_train_record'])
            ev = [(i,e) for i,e in enumerate(events) if e['case']==case]
            logs,parts = {},[]
            for i,r in enumerate(recs):
                path = ROOT/'data'/r['source']
                assert digest(path)==r['sha256']
                dig,scale,_,_ = digital_edf(path,[r['picks'][j] for j in ids])
                flags = cache[r['id']][ids].any(0)
                logs[r['id']] = power(calibrate(dig,scale),r['phase'],flags)
                prev = recs[i-1] if i and recs[i-1]!=cut else None
                part = assemble(r,prev,logs,ev,events)
                if part:
                    part['train'] = np.full(len(part['y']),r['start']<=cut['start'])
                    parts.append(part)
            d = {k:np.concatenate([p[k] for p in parts]) for k in parts[0]}
            assert (d['t'][d['train']]+900).max() < (d['t'][~d['train']]-900).min()
            for tr,key in [(True,'train'),(False,'validation')]:
                m = d['train']==tr
                assert (d['y'][m]==0).sum()==split[key+'_negatives']
                assert sum((d['event'][m]==e['id']).sum()>=10 for _,e in ev)==split[key+'_events']
                print(case,key,m.sum(),d['y'][m].sum(),d['borrow'][m].sum(),'lost',sum(m&~d['common']),d['y'][m&~d['common']].sum(),flush=True)
            if case!='chb05':
                with np.load(DEST/f'{case}.npz') as old:
                    for k in ('x','record','local','event','train','y'):
                        np.testing.assert_array_equal(d[k][~d['borrow']],old[k])
            np.savez_compressed(RUN/'data'/f'{case}.npz',**d)


if __name__=='__main__':
    prepare()
