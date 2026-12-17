"""Conservative CHB-MIT development data curation. See FORECAST_CLEAN.md."""

import argparse
from collections import Counter, defaultdict
from datetime import datetime
import json
from pathlib import Path
import re

import numpy as np
import yaml
from scipy.signal import butter, sosfilt

from .raw_audit import edf_header, sha256
from .record_shift_audit import digital_edf
from forecasting.config import ForecastConfig
from forecasting.edf_smoke import verify_clock, select_channels
from forecasting.features import BANDS
from forecasting.representation_features import minute_summary
from forecasting.pilot import CASE_SPLITS


FS, BLOCK, STRIDE = 256, 1280, 30
NAMES = ForecastConfig().channel_names
EXPECTED = tuple('chb'+x for x in '01 02 03 04 05 06 07 09 10 11 12 13 15 16 24'.split())


def read(p):
    return json.loads(p.read_text(encoding='utf-8'))


def save(p,v):
    p.write_text(json.dumps(v,ensure_ascii=False,allow_nan=False,indent=2),encoding='utf-8')


def annotations(path):
    # Retain every declared onset even when a summary lacks independent clocks.
    result={}
    for block in re.split(r'File Name:\s*',path.read_text(encoding='utf-8-sig'))[1:]:
        name=block.splitlines()[0].strip()
        def clock(key):
            x=re.search(key+r':\s*(\d+:\d+:\d+)',block)
            return x[1] if x else None
        n=re.search(r'Number of Seizures in File:\s*(\d+)',block)
        starts=re.findall(r'Seizure(?:\s+\d+)? Start Time:\s*([\d.]+)\s*seconds',block)
        ends=re.findall(r'Seizure(?:\s+\d+)? End Time:\s*([\d.]+)\s*seconds',block)
        if name in result or not n or len(starts)!=len(ends) or int(n[1])!=len(starts):
            raise ValueError('Ambiguous summary annotation: '+name)
        ev=list(zip(map(float,starts),map(float,ends)))
        if any(not 0<=a<b for a,b in ev) or len({a for a,b in ev})!=len(ev):
            raise ValueError('Invalid event intervals: '+name)
        result[name]=dict(start_clock=clock('File Start Time'),end_clock=clock('File End Time'),events=ev)
    if not result: raise ValueError('Empty summary: '+str(path))
    return result


def metadata(root,case,names,seiz,sums,reserved,old):
    summary=root/case/(case+'-summary.txt')
    if sha256(summary)!=sums[f'{case}/{summary.name}']: raise ValueError('Summary checksum failure: '+case)
    anns=annotations(summary)
    expected={p.split('/')[1] for p in names if p.startswith(case+'/')}
    case_issues=[]
    if expected!=set(anns): case_issues.append('summary_record_inventory_incomplete')
    if {k for k,v in anns.items() if v['events']}!={p.split('/')[1] for p in seiz if p.startswith(case+'/')}:
        case_issues.append('seizure_file_list_disagreement')
    extra={p.name for p in (root/case).glob('*.edf')}-expected
    if extra: case_issues.append('unexpected_local_edf:'+','.join(sorted(extra)))
    records=[]; events=[]
    for name in sorted(expected):
        rel=case+'/'+name
        path=root/rel
        ann=anns.get(name)
        rec=dict(case=case,id=path.stem,source=rel,sha256=sums.get(rel),state='candidate',reasons=[],
                 events=[],clock=None,split='excluded')
        records.append(rec)
        for j,(a,b) in enumerate(ann['events'] if ann else []):
            uid=f'{case}/{path.stem}#{j+1}'
            events.append(dict(id=uid,case=case,record=path.stem,onset_local=a,offset_local=b,onset=None,offset=None))
            rec['events'].append(uid)
        if not path.is_file():
            rec['reasons'].append('missing_edf')
            if rec['events']: case_issues.append('unlocated_seizure_file:'+name)
            continue
        if not ann or not ann['start_clock'] or not ann['end_clock']:
            rec['reasons'].append('no_independent_summary_clock')
            case_issues.append('summary_clock_or_coverage_unverified')
            continue
        try:
            h=edf_header(path)
            date=verify_clock(h,ann)
            if not h['size_matches'] or not rec['sha256']: raise ValueError('EDF size/manifest invalid')
            if path.stem not in reserved and sha256(path)!=rec['sha256']: raise ValueError('EDF SHA256 mismatch')
        except (ValueError,OSError,UnicodeError) as exc:
            rec['reasons'].append(str(exc))
            if rec['events']: case_issues.append('untrusted_seizure_clock:'+name)
            continue
        rec.update(clock=date.isoformat(),duration=h['duration_sec'])
        if path.stem in reserved: rec['reasons'].append('previous_validation_sealed')
        try:
            picks,duplicates=select_channels(h,NAMES)
            if any(h['sample_rates'][i]!=FS for i in picks): raise ValueError('unexpected_sampling_rate')
            rec.update(picks=picks,duplicates=duplicates,n_samples=h['samples_per_channel'][picks[0]])
        except ValueError as exc:
            rec['reasons'].append(str(exc))
    ordered=sorted((r for r in records if r['clock']),key=lambda r:r['clock'])
    origin=datetime.fromisoformat(ordered[0]['clock']) if ordered else None
    last=0
    lookup={r['id']:r for r in records}
    for r in ordered:
        start=(datetime.fromisoformat(r['clock'])-origin).total_seconds()
        if start<last: case_issues.append('overlapping_edf_clocks')
        r.update(start=start,end=start+r['duration'])
        last=r['end']
        if r['id'] in reserved and (r['start'],r['end'])!=(old[r['id']]['start_sec'],old[r['id']]['end_sec']):
            raise ValueError('Sealed timeline changed')
    for e in events:
        r=lookup[e['record']]
        if 'start' in r: e.update(onset=r['start']+e['onset_local'],offset=r['start']+e['offset_local'])
    for r in records:
        if case_issues: r['reasons'].append('case_quarantined')
        if r['reasons']: r['state']='excluded'
    return sorted(records,key=lambda r:(r.get('start',float('inf')),r['id'])),events,sorted(set(case_issues))


def signal_blocks(path,r):
    """Derive actual causal log features and hard flat flags on the endpoint grid."""
    ids=list(r['picks'])
    for group in r['duplicates'].values():
        ids.extend(i for i in group if i not in ids)
    dig,scale,_,_=digital_edf(path,ids)
    if (not all(np.isfinite(v).all() for v in scale.values()) or dig.shape[1]!=r['n_samples']):
        raise ValueError('bad_calibration_or_samples')
    for group in r['duplicates'].values():
        a=ids.index(group[0])
        for other in group[1:]:
            b=ids.index(other)
            if not all(v[a]==v[b] for v in scale.values()) or not np.array_equal(dig[a],dig[b]):
                raise ValueError('conflicting_duplicate_channel')
    dig=dig[:22]
    lo,hi=(scale[k][:22,None] for k in ('dmin','dmax'))
    gain=(scale['pmax'][:22,None]-scale['pmin'][:22,None])/(hi-lo)
    mini,maxi=dig.min(1),dig.max(1)
    if np.any(mini==maxi): raise ValueError('whole_record_flat_channel')
    phase=round(-r['start']*FS)%BLOCK
    count=(dig.shape[1]-phase)//BLOCK
    freq=np.fft.rfftfreq(BLOCK,1/FS); hann=np.hanning(BLOCK)
    sos=butter(4,[.5,45],btype='bandpass',fs=FS,output='sos')
    zi=np.zeros((len(sos),22,2))
    def filtered(d,zi):
        uv=((d.astype(np.float64)-lo)*gain+scale['pmin'][:22,None]).astype(np.float32)
        y,state=sosfilt(sos,uv.astype(np.float64),axis=1,zi=zi)
        return y.astype(np.float32),state
    logs=np.full((count,22,7),np.nan,dtype=np.float32)
    flat=np.zeros((count,22),bool); rails=np.zeros((count,22),dtype=np.uint16)
    outside=np.zeros((count,22),dtype=np.uint16); warm=np.zeros(count,bool)
    for a in range(0,count,24):
        b=min(count,a+24); d=dig[:,phase+a*BLOCK:phase+b*BLOCK]
        dv=d.reshape(22,-1,BLOCK)
        flat[a:b]=(dv.max(2)==dv.min(2)).T
        rails[a:b]=((dv==lo[:,:,None])|(dv==hi[:,:,None])).sum(2).T
        outside[a:b]=((dv<lo[:,:,None])|(dv>hi[:,:,None])).sum(2).T
    clean=~(flat.any(1)|outside.any(1))
    edges=np.flatnonzero(np.diff(np.r_[False,clean,False].astype(int))).reshape(-1,2)
    for first,stop in edges:
        zi.fill(0.)
        # Reset at record start or after each rejected block. No excluded value
        # enters the IIR state; the first 2 s after reset cannot enter a history.
        prefix_ok=first==0 and not np.any((dig[:,:phase]<lo)|(dig[:,:phase]>hi))
        reset=0 if prefix_ok else phase+first*BLOCK
        if prefix_ok and phase: _,zi=filtered(dig[:,:phase],zi)
        warm[first]=phase+first*BLOCK-reset<2*FS
        for a in range(first,stop,24):
            b=min(stop,a+24)
            y,zi=filtered(dig[:,phase+a*BLOCK:phase+b*BLOCK],zi)
            x=y.reshape(22,-1,BLOCK).transpose(1,0,2).astype(np.float64)
            spectrum=np.abs(np.fft.rfft((x-x.mean(-1,keepdims=True))*hann,axis=-1))**2/(FS*np.dot(hann,hann))
            spectrum[...,1:-1]*=2
            values=[np.sqrt(np.mean(x*x,-1)),np.mean(np.abs(np.diff(x,axis=-1)),-1)]
            for low,high in BANDS: values.append(spectrum[...,(freq>=low)&(freq<high)].sum(-1)*FS/BLOCK)
            logs[a:b]=np.log(np.maximum(np.stack(values,-1),1e-12))
    if not np.isfinite(logs[clean]).all(): raise ValueError('nonfinite_feature')
    return phase,logs,flat,rails,outside,warm


def label_record(r,events,phase,flat,ri,outside=None,warm=None):
    start,end=r['start'],r['end']
    bad=np.r_[0,np.cumsum(flat.any(1))]
    oob=np.r_[0,np.cumsum(outside.any(1))] if outside is not None else np.zeros_like(bad)
    restart=np.r_[0,np.cumsum(warm)] if warm is not None else np.zeros_like(bad)
    counts=Counter(); out=[]; exclusions=defaultdict(Counter)
    for t in range(int(np.ceil(start/STRIDE))*STRIDE,int(end)+1,STRIDE):
        if t<=start: continue
        l,h=t-900,t+900
        future=[e['id'] for e in events if t<e['onset']<=h and e['record']==r['id']]
        a,b=round((l-start)*FS),round((t-start)*FS)
        reject=None
        if a<2*FS: reject='insufficient_history_or_warmup'
        elif any(e['onset']<=t and l<e['offset']+3600 for e in events): reject='ictal_or_postictal_history'
        else:
            if (a-phase)%BLOCK or b-a!=180*BLOCK: raise ValueError('Misaligned endpoint grid')
            i=(a-phase)//BLOCK
            if i<0 or i+180>=len(bad): raise ValueError('Invalid block indices')
            if bad[i+180]!=bad[i]: reject='flat_block_in_history'
            elif oob[i+180]!=oob[i]: reject='outside_digital_range_in_history'
            elif restart[i+180]!=restart[i]: reject='filter_restart_warmup'
        key=reject or ('unknown_future' if h>=end else 'known')
        counts[key]+=1
        for uid in future: exclusions[uid][key]+=1
        if reject: continue
        target=-1 if h>=end else int(bool(future))
        out.append(dict(ri=ri,t=t,local=int(t-start),a=a,b=b,target=target,
            event=future[0] if target==1 and len(future)==1 else None,
            ambiguous=(target==1 and len(future)>1)))
    return out,dict(counts),exclusions


def assign_splits(records,rows):
    by_rec=defaultdict(list)
    for i,row in enumerate(rows): by_rec[row['ri']].append(i)
    def counted(ids):
        ids=list(ids)
        counts=Counter(rows[i]['event'] for i in ids if rows[i]['event'])
        return sum(n>=10 for n in counts.values()),sum(rows[i]['target']==0 for i in ids)
    for case in EXPECTED:
        active=[i for i,r in enumerate(records) if r['case']==case and r['state']=='usable']
        cut=None
        for j in range(1,len(active)+1):
            n,neg=counted(k for ri in active[:j] for k in by_rec[ri])
            if n>=2 and neg>=20: cut=j; break
        nv,neg=counted(k for ri in active[cut:] for k in by_rec[ri]) if cut else (0,0)
        for j,ri in enumerate(active):
            records[ri]['split']=('train' if j<cut else 'validation') if cut and nv>=1 and neg>=20 else 'coverage'
    return by_rec


def maximum_pairs(options):
    # Maximum cardinality event -> distinct control EDF, deterministic tie order.
    owner={}
    def put(event,visited):
        for rec in options[event]:
            if rec in visited: continue
            visited.add(rec)
            if rec not in owner or put(owner[rec],visited):
                owner[rec]=event; return True
        return False
    for e in sorted(options,key=lambda e:(len(options[e]),e)): put(e,set())
    return {v:k for k,v in owner.items()}


def match(records,rows,events,by_rec):
    options={}; mappings={}; positive=defaultdict(list)
    for i,r in enumerate(rows):
        if r['event']: positive[r['event']].append(i)
    controls={}
    for ri,r in enumerate(records):
        if r['events'] or r['split'] not in ('train','validation'): continue
        ids=[i for i in by_rec[ri] if rows[i]['target']==0]
        if ids: controls[ri]=(np.array([rows[i]['local'] for i in ids]),np.array(ids))
    index={r['id']:i for i,r in enumerate(records)}
    for e in events:
        uid=e['id']; ri=index[e['record']]; rec=records[ri]; p=positive[uid]
        e.update(positive_unique=len(p),split=rec['split'],match_candidates=0,matched=False)
        if len(p)<10 or rec['split'] not in ('train','validation'): continue
        desired=np.array([rows[i]['local'] for i in p])
        options[uid]=[]
        for ci,(times,ids) in controls.items():
            c=records[ci]
            if (c['case'],c['split'])!=(rec['case'],rec['split']): continue
            j=np.searchsorted(times,desired)
            l=np.clip(j-1,0,len(times)-1); h=np.clip(j,0,len(times)-1)
            ix=np.where(np.abs(times[l]-desired)<=np.abs(times[h]-desired),l,h)
            if np.max(np.abs(times[ix]-desired))<=15 and len(np.unique(ix))==len(ix):
                options[uid].append(ci); mappings[uid,ci]=ids[ix].tolist()
        options[uid].sort(key=lambda ci:(abs(records[ci]['start']-rec['start']),records[ci]['id']))
        e['match_candidates']=len(options[uid])
    chosen=maximum_pairs(options); pairs=[]
    for e in events:
        uid=e['id']
        if uid in chosen:
            ci=chosen[uid]; e.update(matched=True,control_record=records[ci]['id'])
            pairs.append(dict(event=uid,case=e['case'],split=e['split'],control_record=records[ci]['id'],
                positive_rows=positive[uid],negative_rows=mappings[uid,ci]))
    return pairs


def source_policy(repo):
    olddir=repo/'outputs/event_linear_20261106'
    d=read(olddir/'plan.json')
    if sha256(olddir/'plan.json')!=read(olddir/'plan_digest.json')['sha256'] or sha256(olddir/'catalog.json')!=d['frozen'][str(olddir/'catalog.json')]:
        raise ValueError('Previous sealed record catalog changed')
    old={r['record_id']:r for r in read(olddir/'catalog.json')['records'] if r['zone']=='validation'}
    legacy=yaml.safe_load((repo/'configs/preprocessing_legacy.yaml').read_text(encoding='utf-8'))['splits']['group_holdout']
    protected=set(legacy['val_cases']+legacy['test_cases'])|{c for c,s in CASE_SPLITS.items() if s!='train'}|{'chb21'}
    allowed=sorted(set(legacy['train_cases'])-protected)
    if tuple(allowed)!=EXPECTED: raise ValueError('Split policies changed; review before opening EDF')
    return allowed,sorted(protected),old,d


def run(repo,out):
    root=repo/'data'
    allowed,protected,old,prior=source_policy(repo)
    if out.exists(): raise FileExistsError('New output directory required')
    out.mkdir(parents=True); (out/'features').mkdir()
    method=Path(__file__).with_name('FORECAST_CLEAN.md'); (out/'METHOD.md').write_bytes(method.read_bytes())
    for key in ('SHA256SUMS.txt','RECORDS-WITH-SEIZURES'):
        if sha256(root/key)!=prior['frozen'][str(root/key)]: raise ValueError('Local master manifest changed')
    sums={p.lstrip('*').removeprefix('./'):h for h,p in (line.split(maxsplit=1) for line in (root/'SHA256SUMS.txt').read_text().splitlines())}
    if sha256(root/'RECORDS')!=sums['RECORDS']: raise ValueError('Record manifest changed')
    names=set((root/'RECORDS').read_text().splitlines()); seiz=set((root/'RECORDS-WITH-SEIZURES').read_text().splitlines())
    save(out/'policy.json',dict(candidates=allowed,excluded_cases=protected,previous_sealed_records=sorted(old),
        protocol=ForecastConfig().protocol(),channels=NAMES,source_manifest_sha256=sha256(root/'SHA256SUMS.txt'),
        method_sha256=sha256(method),implementation_sha256=sha256(__file__),test_eeg_opened=False,model_fitted=False))
    records=[]; events=[]; rows=[]; case_issues={}
    for case in allowed:
        rs,ev,issues=metadata(root,case,names,seiz,sums,set(old),old)
        print(f'CLEAN {case}: {len(rs)} records, {len(ev)} events, issues={issues}',flush=True)
        case_issues[case]=issues
        for r in rs:
            ri=len(records); records.append(r)
            if r['state']!='candidate': continue
            try:
                phase,logs,flat,rails,outside,warm=signal_blocks(root/r['source'],r)
            except ValueError as exc:
                r.update(state='excluded'); r['reasons'].append(str(exc)); continue
            block_rows,counts,reasons=label_record(r,ev,phase,flat,ri,outside,warm)
            for e in ev:
                if e['id'] in reasons: e['window_reasons']=dict(reasons[e['id']])
            kept=np.zeros(len(logs),bool)
            for row in block_rows:
                i=(row['a']-phase)//BLOCK; kept[i:i+180]=True
            r.update(phase=phase,window_counts=counts,flat_5s_blocks=int(flat.any(1).sum()),
                rail_channel_samples=int(rails.sum()),usable_unique_seconds=int(kept.sum())*5,
                flat_blocks=np.flatnonzero(flat.any(1)).tolist(),oob_blocks=np.flatnonzero(outside.any(1)).tolist(),
                oob_channel_samples=int(outside.sum()),warm_blocks=np.flatnonzero(warm).tolist())
            if not kept.any():
                r.update(state='excluded'); r['reasons'].append('no_clean_history'); continue
            path=out/'features'/(r['id']+'.npz')
            np.savez_compressed(path,block_ids=np.flatnonzero(kept),log_features=logs[kept],rail_counts=rails[kept])
            r.update(state='usable',features=path.relative_to(out).as_posix(),features_sha256=sha256(path))
            rows.extend(block_rows)
        events.extend(ev)
    by_rec=assign_splits(records,rows)
    pairs=match(records,rows,events,by_rec)
    event_num={e['id']:i for i,e in enumerate(events)}
    np.savez_compressed(out/'endpoints.npz',record=np.array([r['ri'] for r in rows],np.int32),
        endpoint_sec=np.array([r['t'] for r in rows],np.int64),start_sample=np.array([r['a'] for r in rows],np.int64),
        end_sample=np.array([r['b'] for r in rows],np.int64),target=np.array([r['target'] for r in rows],np.int8),
        event=np.array([event_num.get(r['event'],-1) for r in rows],np.int32),
        multiple_events=np.array([r['ambiguous'] for r in rows],bool))
    for e in events:
        rec=next(r for r in records if r['id']==e['record'])
        e['record_reasons']=rec['reasons']
    save(out/'records.json',records); save(out/'events.json',events); save(out/'matched_controls.json',pairs)
    save(out/'case_issues.json',case_issues)
    summarize(out)


class CleanDataset:
    """Verified record-local minute feature reader; row IDs index endpoints.npz."""
    def __init__(self,root):
        self.root=Path(root); self.records=read(self.root/'records.json')
        with np.load(self.root/'endpoints.npz',allow_pickle=False) as data: self.index=dict(data)
        self.cache=None

    def __len__(self): return len(self.index['target'])

    def __getitem__(self,row_id):
        if not 0<=row_id<len(self): raise IndexError(row_id)
        ri=int(self.index['record'][row_id]); rec=self.records[ri]
        if self.cache is None or self.cache[0]!=ri:
            path=self.root/rec['features']
            if sha256(path)!=rec['features_sha256']: raise ValueError('Feature checksum mismatch')
            with np.load(path,allow_pickle=False) as data: self.cache=(ri,data['block_ids'],data['log_features'])
        _,ids,x=self.cache
        a=(int(self.index['start_sample'][row_id])-rec['phase'])//BLOCK; j=np.searchsorted(ids,a)
        if not np.array_equal(ids[j:j+180],np.arange(a,a+180)): raise ValueError('Noncontiguous input')
        return minute_summary(x[j:j+180]),int(self.index['target'][row_id])


def summarize(out):
    ds=CleanDataset(out); rec=ds.records; events=read(out/'events.json'); issues=read(out/'case_issues.json')
    cases=[]
    for c in EXPECTED:
        rs=[r for r in rec if r['case']==c]; es=[e for e in events if e['case']==c]
        idx=np.isin(ds.index['record'],[i for i,r in enumerate(rec) if r['case']==c]); y=ds.index['target'][idx]
        tr=sum(e['split']=='train' and e['matched'] for e in es); va=sum(e['split']=='validation' and e['matched'] for e in es)
        cases.append(dict(case=c,edf_expected=len(rs),edf_with_inputs=sum(r['state']=='usable' for r in rs),
            events=len(es),events_with_unique_positive=sum(e['positive_unique']>0 for e in es),
            qualifying_events=sum(e['positive_unique']>=10 for e in es),matched_train=tr,matched_validation=va,
            known=int((y>=0).sum()),positive=int((y==1).sum()),unknown=int((y<0).sum()),
            unique_input_hours=sum(r.get('usable_unique_seconds',0) for r in rs)/3600,
            status='quarantined' if issues[c] else 'matched_ready' if tr>=2 and va>=1 else
                   'chronological_only' if any(r['split']=='validation' for r in rs) else 'coverage_only'))
    save(out/'cohort.json',cases)
    print('COHORT',[(c['case'],c['status'],c['matched_train'],c['matched_validation']) for c in cases],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--repo',required=True,type=Path); p.add_argument('--out',required=True,type=Path)
    a=p.parse_args(); run(a.repo.resolve(),a.out.resolve())
