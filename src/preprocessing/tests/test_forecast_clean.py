import numpy as np
import pytest

from preprocessing import forecast_clean as cl
from preprocessing._utils import apply_causal_bandpass
from forecasting.features import minute_power_features


def test_record_boundary_unknown_and_flat_history_only():
    rec=dict(id='r',start=0,end=3600)
    flat=np.zeros((720,22),bool)
    rows,_,_=cl.label_record(rec,[],0,flat,0)
    scores={r['t']:r['target'] for r in rows}
    assert min(scores)==930 and scores[2670]==0 and scores[2700]==-1
    flat[200,5]=True
    now,_,_=cl.label_record(rec,[],0,flat,0)
    t={r['t'] for r in now}
    assert 990 in t and 1020 not in t and 1920 in t


def test_exact_future_edge_and_prior_seizure_in_bad_record():
    rec=dict(id='a',start=0,end=7200)
    flat=np.zeros((1440,22),bool)
    events=[dict(id='e1',record='a',onset=2100,offset=2140),dict(id='e2',record='a',onset=2200,offset=2220)]
    rows,_,_=cl.label_record(rec,events,0,flat,0)
    by_t={r['t']:r for r in rows}
    assert by_t[1170]['target']==0 and by_t[1200]['event']=='e1'
    assert by_t[1500]['ambiguous'] and by_t[1500]['target']==1
    assert 2100 not in by_t and 6690 not in by_t and 6720 in by_t
    other=dict(id='b',start=2300,end=5000)
    assert not cl.label_record(other,events,0,np.zeros((540,22),bool),1)[0]


def test_pairing_reassigns_capacity_and_never_uses_other_splits():
    assert cl.maximum_pairs({'a':[0,1],'b':[0,2],'c':[0,2]})=={'a':1,'c':0,'b':2}
    records=[dict(id=str(i),case='chb02',split=split,events=ev,start=i*3600) for i,(split,ev) in
        enumerate([('train',['e']),('validation',[]),('train',[]),('train',[])])]
    rows=[]; groups={}
    for i,rec in enumerate(records):
        groups[i]=[]
        for k in range(10):
            groups[i].append(len(rows))
            rows.append(dict(ri=i,local=930+30*k+(14 if i==3 else 0),target=int(i==0),event='e' if i==0 else None))
    events=[dict(id='e',case='chb02',record='0')]
    result=cl.match(records,rows,events,groups)
    assert len(result)==1 and result[0]['control_record']=='2' and events[0]['match_candidates']==2
    assert not set(result[0]['positive_rows'])&set(result[0]['negative_rows'])


def test_split_requires_events_not_many_windows_from_one_event():
    rs=[dict(id=str(i),case='chb01',state='usable',split='excluded') for i in range(4)]
    rows=[dict(ri=i,target=int(k>=20),event=str(i) if k>=20 else None) for i in range(4) for k in range(32)]
    cl.assign_splits(rs,rows)
    assert [r['split'] for r in rs]==['train','train','validation','validation']
    for r in rows:
        if r['event']: r['event']='same'
    cl.assign_splits(rs,rows)
    assert {r['split'] for r in rs}=={'coverage'}


def test_block_stream_matches_uninterrupted_causal_waveforms(monkeypatch):
    rng=np.random.default_rng(7)
    d=rng.integers(-100,100,(22,cl.BLOCK*28+400),dtype=np.int16)
    s={k:np.full(22,v,dtype=float) for k,v in [('dmin',-32768),('dmax',32767),('pmin',-32768),('pmax',32767)]}
    phase=256
    d[0,phase+2*cl.BLOCK:phase+3*cl.BLOCK]=1
    d[3,phase+10]=32767
    monkeypatch.setattr(cl,'digital_edf',lambda path,ids:(d,s,256,1))
    r=dict(picks=list(range(22)),duplicates={},n_samples=d.shape[1],start=4)
    p,logs,flat,rails,oob,warm=cl.signal_blocks(None,r)
    assert p==phase and flat[2,0] and rails[0,3]==1 and warm[3] and not oob.any()
    assert np.isnan(logs[2]).all()
    reset=p+3*cl.BLOCK
    filt,_=apply_causal_bandpass(d[:,reset:].astype(np.float32),256)
    for start in (4,14):
        a=p+start*cl.BLOCK
        win=filt[:,a-reset:a-reset+12*cl.BLOCK].reshape(22,12,cl.BLOCK).transpose(1,0,2)
        np.testing.assert_allclose(cl.minute_summary(logs[start:start+12])[0],minute_power_features(win,256),rtol=0,atol=2e-5)


def test_outside_range_is_quarantined_and_cannot_leak_through_filter(monkeypatch):
    rng=np.random.default_rng(12)
    d=rng.integers(-100,100,(22,30*cl.BLOCK),dtype=np.int16)
    s={k:np.full(22,v,float) for k,v in [('dmin',-2048),('dmax',2047),('pmin',-800),('pmax',800)]}
    monkeypatch.setattr(cl,'digital_edf',lambda path,ids:(d,s,256,1))
    r=dict(picks=list(range(22)),duplicates={},n_samples=d.shape[1],start=0)
    d[2,5*cl.BLOCK+8]=3000
    _,logs,_,_,outside,warm=cl.signal_blocks(None,r)
    assert outside[5,2]==1 and np.isnan(logs[5]).all() and warm[6] and not warm[7]
    d[2,5*cl.BLOCK+8]=-31000
    _,again,*_=cl.signal_blocks(None,r)
    np.testing.assert_array_equal(logs[6:],again[6:])
    flags=np.zeros((720,22),np.uint16); flags[200,0]=1
    restart=np.zeros(720,bool); restart[201]=True
    rows,_,_=cl.label_record(dict(id='r',start=0,end=3600),[],0,np.zeros_like(flags,bool),0,flags,restart)
    assert all(not(r['a'] < 202*cl.BLOCK and r['b'] > 200*cl.BLOCK) for r in rows)
