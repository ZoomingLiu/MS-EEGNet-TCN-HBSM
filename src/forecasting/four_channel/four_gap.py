"""Sensitivity only: use previous same-case EDF for missing history, keeping real gaps."""
from collections import Counter
import numpy as np
from preprocessing.channel_audit import cohort, OUT, SOURCE, read, save, visible, LAYOUTS, record_grid
from .four_power import DEST
from preprocessing.channel_audit import partition_feasibility
from preprocessing.channel_coverage import passes, controls


def audit():
    records,_ = cohort()
    events = read(SOURCE/'events.json')
    plan = read(OUT/'results.json')['histories']['15']['joint_4']
    result = {}
    with np.load(OUT/'quality.npz') as cache:
        for case in sorted(set(r['case'] for r in records)):
            recs = sorted([r for r in records if r['case']==case],key=lambda r:r['start'])
            ev = [(i,e) for i,e in enumerate(events) if e['case']==case]
            cutoff = plan['splits'][case].get('last_train_record')
            grids = {}
            for i,r in enumerate(recs):
                g = grids[i] = record_grid(r,ev,15,15)
                f = cache[r['id']][LAYOUTS[4]].any(0)
                v = visible(f[1:],f[0],r['phase'])
                m = g['masks']['extended'] = g['masks']['time_only'].copy()
                m[m] = passes(v[((g['a'][m]-r['phase'])//1280)[:,None]+np.arange(180)])
            gaps,added = [],Counter()
            old = {e['id']:plan['unique_endpoints'][e['id']] for _,e in ev if e['id'] in plan['unique_endpoints']}
            for i,(a,b) in enumerate(zip(recs,recs[1:]),1):
                gap = b['start']-a['end']
                gaps.append(gap)
                if a['id']==cutoff or not 0<=gap<=15:
                    continue
                g = grids[i]
                mask = (g['a']<0) & (g['target']>=0)
                for _,e in ev:
                    mask &= ~((e['onset']<=g['t']) & (g['t']-900<e['offset']+3600))
                for j in np.flatnonzero(mask):
                    start = g['t'][j]-900
                    if start<a['start']+2:
                        continue
                    window = np.zeros(180,bool)
                    for r in (a,b):
                        f = cache[r['id']][LAYOUTS[4]].any(0)
                        v = visible(f[1:],f[0],r['phase'])
                        offset = (r['start']+r['phase']/256-start)/5
                        assert offset==int(offset)
                        ids = np.arange(180)-int(offset)
                        ok = (ids>=0)&(ids<len(v))
                        window[ok] = v[ids[ok]]
                    if passes(window):
                        g['masks']['extended'][j] = True
                        ei = g['event'][j]
                        added[events[ei]['id'] if ei>=0 else ('negative' if g['target'][j]==0 else 'multiple')] += 1
            new = [k for k,n in old.items() if n<10<=n+added[k]]
            result[case] = dict(min_gap=min(gaps),short=sum(g<=15 for g in gaps),total=len(gaps),
                                original=sum(n>=10 for n in old.values()),new=new,added=dict(added))
            split = partition_feasibility(recs,grids,'extended',10)
            # A control EDF must not supply signal to any positive history.
            # Also reject control windows borrowing data from such an EDF.
            used = {r['id'] for r in recs if r['events']}
            for i,r in enumerate(recs):
                g = grids[i]
                borrowed = g['masks']['extended'] & (g['a']<0)
                if np.any(borrowed & (g['target']==1)):
                    used.add(recs[i-1]['id'])
                if split['eligible'] and i and recs[i-1]['id']==split['last_train_record']:
                    assert not borrowed.any()
            for i,r in enumerate(recs):
                g = grids[i]
                m = g['masks']['control'] = g['masks']['extended'].copy()
                if r['id'] in used:
                    m[g['target']==0] = False
                elif i and recs[i-1]['id'] in used:
                    m[g['a']<0] = False
            pairs = controls(recs,grids,events,'control',{case:split})
            result[case].update(split=split,pairs=pairs)
            print(case,split,pairs if new else '')
    save(DEST/'gap_audit.json',result)


if __name__=='__main__':
    audit()
