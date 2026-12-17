"""Development-only quality audit. Run from src with -m preprocessing.channel_audit."""
from eeg_pipeline.paths import project_root
from eeg_pipeline.chbmit_paths import COVERAGE as OUT
import numpy as np
from .forecast_coverage_sensitivity import read, digest, save, record_grid, partition_feasibility
from .forecast_masked import good_blocks

ROOT = project_root()
SOURCE = ROOT / 'outputs/clean_forecast_20261106_v2'
LAYOUTS = {2: [1,13], 4: [1,2,13,14], 8: [0,1,2,3,12,13,14,15], 22: list(range(22))}


def cohort():
    policy = read(SOURCE/'policy.json')
    records = [r for r in read(SOURCE/'records.json') if 'phase' in r]
    for r in records:
        if (r['case'] not in policy['candidates'] or r['case'] in policy['excluded_cases']
                or r['id'] in policy['previous_sealed_records']
                or set(r['reasons']) - {'no_clean_history'}):
            raise ValueError(r['id'])
    return records, policy['protocol']['channel_names']


def visible(bad, prefix, phase):
    valid = ~bad.copy()
    valid[..., 1:] &= ~bad[..., :-1]
    valid[..., 0] &= (~prefix) & (phase >= 512)
    return valid


def extract():
    from .record_shift_audit import digital_edf
    OUT.mkdir(parents=True, exist_ok=True)
    records, names = cohort()
    flags = {}
    for i, r in enumerate(records):
        path = ROOT/'data'/r['source']
        if digest(path) != r['sha256']:
            raise ValueError(path)
        x, scale, _, _ = digital_edf(path, r['picks'])
        p = r['phase']
        lo, hi = (scale[k].astype(int)[:, None] for k in ('dmin','dmax'))
        prefix = ((x[:,:p]<lo) | (x[:,:p]>hi)).any(1)
        blocks = x[:,p:p+len(good_blocks(r))*1280].reshape(22,-1,1280)
        low, high = blocks.min(2), blocks.max(2)
        flat, outside = low == high, (low < lo) | (high > hi)
        for m, key in [(flat,'flat_blocks'), (outside,'oob_blocks')]:
            np.testing.assert_array_equal(np.flatnonzero(m.any(0)), r[key])
        bad = flat | outside
        np.testing.assert_array_equal(visible(bad.any(0), prefix.any(), p), good_blocks(r))
        flags[r['id']] = np.column_stack([prefix,bad])
        if i%40 == 0:
            print(i+1, r['id'], flush=True)
    np.savez_compressed(OUT/'quality.npz', **flags, source_hash=digest(SOURCE/'records.json'))
    print('Verified',len(flags))


if __name__ == '__main__':
    extract()
