from collections import Counter
import numpy as np
from .channel_audit import (LAYOUTS, OUT, SOURCE, cohort, digest, read, save, visible,
                            record_grid, partition_feasibility)


def passes(x):
    minutes = x.reshape(*x.shape[:-1], x.shape[-1]//12, 12).sum(-1)
    gap = (~x[..., :-3] & ~x[..., 1:-2] & ~x[..., 2:-1] & ~x[..., 3:]).any(-1)
    return ((x.sum(-1)*10 >= 9*x.shape[-1]) & (minutes.min(-1) >= 8)
            & (minutes[..., -1] >= 10) & x[..., -1] & ~gap)


def controls(records, grids, events, key, splits):
    from collections import defaultdict
    from .forecast_clean import match
    times = {r['id']:r['start'] for r in records}
    rows, by_rec, recs = [], defaultdict(list), []
    for i,r in enumerate(records):
        s = splits[r['case']]
        split = 'coverage'
        if s['eligible']:
            split = 'train' if r['start'] <= times[s['last_train_record']] else 'validation'
        recs.append(dict(r, split=split))
        if not s['eligible']:
            continue
        g = grids[i]
        for j in np.flatnonzero(g['masks'][key]):
            e = g['event'][j]
            by_rec[i].append(len(rows))
            rows.append(dict(local=g['t'][j]-r['start'],target=g['target'][j],
                             event=events[e]['id'] if e>=0 else None))
    pairs = match(recs,rows,[e.copy() for e in events if e['record'] in times],by_rec)
    for case,s in splits.items():
        for part in ('train','validation'):
            s['matched_'+part] = sum(p['case']==case and p['split']==part for p in pairs)
    return [{k:p[k] for k in ('event','split','control_record')} for p in pairs]


def evaluate(history):
    records, names = cohort()
    events = read(SOURCE/'events.json')
    grids = {}
    with np.load(OUT/'quality.npz') as cache:
        if cache['source_hash'].item() != digest(SOURCE/'records.json'):
            raise ValueError('Stale flags')
        for i,r in enumerate(records):
            ev = [(j,e) for j,e in enumerate(events) if e['case']==r['case']]
            g = grids[i] = record_grid(r, ev, history, 15)
            m = g['masks']
            keep = m['time_only']
            idx = ((g['a'][keep]-r['phase'])//1280)[:,None]+np.arange(history*12)
            flags = cache[r['id']]
            channels = passes(visible(flags[:,1:], flags[:,0], r['phase'])[:,idx])
            for n,ids in LAYOUTS.items():
                merged = flags[ids].any(0)
                joint = passes(visible(merged[1:], merged[0], r['phase'])[idx])
                separate = channels[ids].all(0)
                if np.any(joint & ~separate):
                    raise AssertionError(r['id'])
                for mode, ok in [('joint',joint),('separate',separate)]:
                    key = f'{mode}_{n}'
                    m[key] = keep.copy()
                    m[key][keep] = ok
    cases = sorted({r['case'] for r in records})
    decoded = {r['id'] for r in records}
    universe = [j for j,e in enumerate(events) if e['record'] in decoded]
    result = {}
    for key in ['time_only','strict']+[f'{mode}_{n}' for n in reversed(LAYOUTS)
                                       for mode in ('joint','separate')]:
        counts, hits, splits = Counter(), Counter(), {}
        for g in grids.values():
            mask = g['masks'][key]
            counts.update(map(int,g['target'][mask]))
            hits.update(map(int,g['event'][mask]))
        for case in cases:
            part = {i:g for i,g in grids.items() if records[i]['case']==case}
            splits[case] = partition_feasibility(records,part,key,10)
        pairs = controls(records, grids, events, key, splits)
        paired = [c for c,s in splits.items() if s['matched_train']>=2 and s['matched_validation']>=1]
        result[key] = dict(pairs=pairs, paired=paired, positive=counts[1], negative=counts[0], unknown=counts[-1],
            events=sum(hits[j]>=10 for j in universe),
            cases=len({events[j]['case'] for j in universe if hits[j]>=10}),
            eligible=[c for c,s in splits.items() if s['eligible']], splits=splits,
            unique_endpoints={events[j]['id']:hits[j] for j in universe})
    return result


if __name__ == '__main__':
    records,names = cohort()
    results = {h:evaluate(h) for h in [15,10,5]}
    for h,expected in [(15,(265,10)), (10,(373,15)), (5,(510,19))]:
        row = results[h]['joint_22']
        np.testing.assert_equal((row['positive'],row['events']),expected)
    for h,rows in results.items():
        for k,r in rows.items():
            print(h,k,r['events'],r['cases'],r['positive'],r['negative'],r['unknown'],r['eligible'], r['paired'])
    print('events',len(row['unique_endpoints']))
    save(OUT/'results.json',dict(layouts={n:[names[i] for i in ids] for n,ids in LAYOUTS.items()},
         hashes={f:digest(SOURCE/f) for f in ['policy.json','events.json','records.json']},
         quality_hash=digest(OUT/'quality.npz'), histories=results))
