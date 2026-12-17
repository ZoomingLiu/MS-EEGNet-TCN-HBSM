"""Rebuild the 60 five-second positions of each frozen five-minute history."""
import numpy as np
from forecasting.four_channel.joined_four import (RUN,CASES,OUT,ROOT,SOURCE,DEST,cohort,read,digest,power,LAYOUTS,assemble)

from eeg_pipeline.chbmit_paths import RESOLUTION as BASE


def aggregate(blocks,seconds):
    width=seconds//5
    assert seconds in (60,30,15,5)
    grouped=blocks.reshape(len(blocks),60//width,width,20)
    count=np.isfinite(grouped[...,0]).sum(2)
    means=np.nansum(grouped,axis=2)/np.maximum(count[...,None],1).astype(np.float32)
    if not count.all():
        minutes=np.nanmean(blocks.reshape(-1,5,12,20),axis=2)
        means=np.where(count[...,None]>0,means,minutes.repeat(12//width,axis=1))
    assert np.isfinite(means).all()
    return means


def rebuild():
    from preprocessing.record_shift_audit import digital_edf,calibrate
    (BASE/'data').mkdir(parents=True,exist_ok=True)
    audit=read(OUT/'results.json')
    assert digest(OUT/'quality.npz')==audit['quality_hash']
    for k,h in audit['hashes'].items():
        assert digest(SOURCE/k)==h
    records,names=cohort()
    plan=read(DEST/'gap_audit.json')
    events=read(SOURCE/'events.json')
    ids=LAYOUTS[4]
    assert [names[i] for i in ids]==audit['layouts']['4']
    with np.load(OUT/'quality.npz') as cache:
        for case in CASES:
            ev=[(i,e) for i,e in enumerate(events) if e['case']==case]
            recs=sorted([r for r in records if r['case']==case],key=lambda r:r['start'])
            cut=plan[case]['split']['last_train_record']
            logs,parts={},[]
            for i,r in enumerate(recs):
                path=ROOT/'data'/r['source']
                assert digest(path)==r['sha256']
                dig,scale,_,_=digital_edf(path,[r['picks'][j] for j in ids])
                flags=cache[r['id']][ids].any(0)
                logs[r['id']]=power(calibrate(dig,scale),r['phase'],flags)
                prev=recs[i-1] if i and recs[i-1]['id']!=cut else None
                a=assemble(r,prev,logs,ev,events,return_blocks=True)
                if a is not None:
                    parts.append(a)
            blocks=np.concatenate(parts)
            with np.load(RUN/'data'/f'{case}.npz') as f:
                np.testing.assert_array_equal(aggregate(blocks,60),f['x'][f['common'],-5:])
                valid=(~f['train'])[f['common']]
                clean=np.isfinite(blocks).all((1,2))
                print(case,len(blocks),clean.sum(),(valid&clean).sum(),f['y'][f['common']][valid&clean].sum(),flush=True)
            np.savez_compressed(BASE/'data'/f'{case}.npz',blocks=blocks)


if __name__=='__main__':
    rebuild()
