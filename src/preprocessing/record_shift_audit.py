"""Read-only numerical audit of the frozen two-patient head-control cohort."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd  # Load numerical runtime before transitive torch imports on Windows.
from scipy.stats import spearmanr

from ._utils import apply_causal_bandpass
from .raw_audit import edf_header, parse_summary, sha256
from forecasting.config import ForecastConfig
from forecasting.edf_smoke import select_channels, verify_clock


CASES = ('chb01','chb03')
FAMILIES = ('rms','line_length','delta','theta','alpha','beta','gamma')
QUALITY = ('rms_uv','line_length_uv','highfreq_ratio','above500_fraction',
           'rail_fraction','flat_fraction','max_step_uv','repeat_fraction')
CORRELATES = ('rms_uv','line_length_uv','highfreq_ratio','above500_fraction','rail_fraction','z5_fraction')
ARMS = ('statistics','tcn')
SEEDS = (42,43,44)
FS, BLOCK = 256, 1280


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def save(path, value):
    with Path(path).open('x',encoding='utf-8') as f:
        json.dump(value,f,ensure_ascii=False,indent=2,allow_nan=False)
        f.write('\n')


def freeze_check(hashes):
    for path, expected in hashes.items():
        if sha256(path) != expected:
            raise ValueError('Frozen file changed: '+path)


def digital_edf(path, picks):
    """Independent EDF int16 parsing, with no amplitude-based unit guessing."""
    with Path(path).open('rb') as f:
        fixed = f.read(256)
        n, head, frames = int(fixed[252:256]),int(fixed[184:192]),int(fixed[236:244])
        fields, at, raw = {},0,f.read(head-256)
    for key,width in [('label',16),('transducer',80),('unit',8),('pmin',8),('pmax',8),
                      ('dmin',8),('dmax',8),('prefilter',80),('samples',8),('reserved',32)]:
        fields[key] = [raw[at+i*width:at+(i+1)*width].decode('latin1').strip() for i in range(n)]
        at += width*n
    lengths = np.array(fields['samples'],dtype=int)
    if len(set(lengths[picks]))!=1:
        raise ValueError('Selected channels have unequal sample counts')
    offsets = np.r_[0,np.cumsum(lengths)]
    mapped = np.memmap(path,dtype='<i2',mode='r',offset=head,shape=(frames,int(lengths.sum())))
    digital = np.stack([mapped[:,offsets[i]:offsets[i+1]].reshape(-1) for i in picks])
    del mapped
    numbers = {k:np.array(fields[k],dtype=float)[picks] for k in ('pmin','pmax','dmin','dmax')}
    if (np.any(numbers['pmax']<=numbers['pmin']) or np.any(numbers['dmax']<=numbers['dmin'])
            or any(fields['unit'][i].lower() not in ('uv','µv','μv') for i in picks)):
        raise ValueError('Invalid physical scaling')
    return digital,numbers,int(lengths[picks[0]]),frames


def calibrate(digital, scaling):
    return ((digital.astype(np.float64)-scaling['dmin'][:,None])
            *(scaling['pmax']-scaling['pmin'])[:,None]
            /(scaling['dmax']-scaling['dmin'])[:,None]+scaling['pmin'][:,None])


def grid_masks(rows, record_index, n_samples):
    selected = [(i,r) for i,r in enumerate(rows) if any(s[0]==record_index for s in r['segments'])]
    phases = {r['segments'][0][1]%BLOCK for _,r in selected}
    if len(phases)>1 or any(len(r['segments'])!=1 for _,r in selected):
        raise ValueError('Expected one record-local five-second grid')
    phase = next(iter(phases),0)
    count = (n_samples-phase)//BLOCK
    eligible, supervised = np.zeros(count,bool),np.zeros(count,bool)
    bounds = []
    for i,r in selected:
        ri,left,right = r['segments'][0]
        if ri!=record_index or (left-phase)%BLOCK or (right-phase)%BLOCK or right-left!=900*FS:
            raise ValueError('Invalid input sample geometry')
        a,b = (left-phase)//BLOCK,(right-phase)//BLOCK
        if not 0<=a<b<=count:
            raise ValueError('Input outside EEG')
        eligible[a:b] = True
        if r['target_observed']:
            supervised[a:b] = True
        bounds.append((i,a,b))
    return phase,eligible,supervised,bounds


def window_metrics(filtered, digital, scaling, phase):
    """Unique five-second windows; same log features as the cached representation."""
    count = (filtered.shape[1]-phase)//BLOCK
    logs = np.empty((count,filtered.shape[0],7),np.float64)
    quality = {k:np.empty((count,filtered.shape[0]),np.float64) for k in QUALITY}
    frequencies = np.fft.rfftfreq(BLOCK,1/FS)
    hann = np.hanning(BLOCK)
    bands = ((.5,4),(4,8),(8,13),(13,30),(30,45))
    for a in range(0,count,24):
        b = min(a+24,count)
        x = filtered[:,phase+a*BLOCK:phase+b*BLOCK].reshape(-1,b-a,BLOCK).transpose(1,0,2).astype(np.float64)
        d = digital[:,phase+a*BLOCK:phase+b*BLOCK].reshape(-1,b-a,BLOCK).transpose(1,0,2)
        dx = np.abs(np.diff(x,axis=-1))
        rms, length = np.sqrt(np.mean(x*x,axis=-1)),dx.mean(axis=-1)
        fft = np.fft.rfft((x-x.mean(axis=-1,keepdims=True))*hann,axis=-1)
        psd = np.abs(fft)**2/(FS*np.sum(hann**2))
        psd[...,1:-1] *= 2
        powers = np.stack([psd[...,(frequencies>=lo)&(frequencies<hi)].sum(-1)*FS/BLOCK for lo,hi in bands],axis=-1)
        logs[a:b] = np.log(np.maximum(np.concatenate((rms[...,None],length[...,None],powers),axis=-1),1e-12))
        values = dict(rms_uv=rms,line_length_uv=length,
            highfreq_ratio=powers[...,-1]/np.maximum(powers.sum(-1),1e-12),
            above500_fraction=np.mean(np.abs(x)>500,axis=-1),
            rail_fraction=np.mean((d==scaling['dmin'][None,:,None])|(d==scaling['dmax'][None,:,None]),axis=-1),
            flat_fraction=(d.max(-1)==d.min(-1)).astype(float),
            max_step_uv=dx.max(-1),repeat_fraction=np.mean(np.diff(d.astype(np.int32),axis=-1)==0,axis=-1))
        for name,value in values.items(): quality[name][a:b] = value
    return logs,quality


def summarize_minutes(logs):
    if logs.shape[0]!=12:
        raise ValueError('Need twelve complete five-second windows')
    t = (np.arange(12)+.5)/12
    t -= t.mean()
    slope = np.sum(logs*t[:,None,None],axis=0)/np.sum(t*t)
    return np.concatenate((logs.mean(0).ravel(),logs.std(0).ravel(),slope.ravel())).astype(np.float32)


def fully_observed(records, row):
    candidates = sorted((r['start_sec'],r['end_sec']) for r in records if
        (r['subject_id'],r['session_id'],r['split'])==(row['subject_id'],row['session_id'],row['split'])
        and r['annotation_complete'])
    start, end = row['endpoint_sec'],row['forecast_end_sec']
    if not any(a<=end<b for a,b in candidates): return False
    cursor = start
    for a,b in candidates:
        if b<=cursor: continue
        if a>cursor: return False
        cursor = max(cursor,b)
        if cursor>=end: return True
    return False


def audit_rows(index):
    for row in index['rows']:
        ri,a,b = row['segments'][0]
        rec = index['records'][ri]
        if len(row['segments'])!=1 or (rec['subject_id'],rec['session_id'],rec['split'])!=(row['subject_id'],row['session_id'],row['split']):
            raise ValueError('Cross-record/split history')
        if (abs(rec['start_sec']+a/FS-row['history_start_sec'])>1e-8
                or abs(rec['start_sec']+b/FS-row['endpoint_sec'])>1e-8
                or row['endpoint_sec']-row['history_start_sec']!=900
                or row['forecast_end_sec']-row['endpoint_sec']!=900):
            raise ValueError('Sample/time alignment mismatch')
        events = [e for e in index['events'] if (e['subject_id'],e['session_id'])==(row['subject_id'],row['session_id'])]
        if any(e['onset_sec']<=row['endpoint_sec'] and row['history_start_sec']<e['offset_sec']+3600 for e in events):
            raise ValueError('Excluded EEG present in input')
        observed = fully_observed(index['records'],row)
        target = int(any(row['endpoint_sec']<e['onset_sec']<=row['forecast_end_sec'] for e in events)) if observed else -1
        if observed!=row['target_observed'] or target!=row['target']:
            raise ValueError('Independent target mismatch')


def safe_rho(x,y):
    x,y = np.asarray(x),np.asarray(y)
    if len(x)<5 or np.ptp(x)==0 or np.ptp(y)==0: return None
    return float(spearmanr(x,y).statistic)


def load_scores(root,index):
    scores, hashes = {},{}
    for arm in ARMS:
        for seed in SEEDS:
            values = np.full(len(index['rows']),np.nan)
            for split in ('train','validation'):
                path = root/f'{arm}_seed{seed}/epoch_0030'/split/'predictions.csv'
                frame = pd.read_csv(path,float_precision='round_trip')
                ids = [i for i,r in enumerate(index['rows']) if r['split']==split]
                if frame.row_id.tolist()!=ids: raise ValueError('Prediction row mismatch')
                for field in ('subject_id','session_id','record_id','target','target_observed','endpoint_sec','history_start_sec','forecast_end_sec'):
                    if frame[field].tolist()!=[index['rows'][i][field] for i in ids]:
                        raise ValueError('Prediction identity mismatch: '+field)
                values[ids] = frame.risk.to_numpy()
                hashes[str(path)] = sha256(path)
            if not np.isfinite(values).all(): raise ValueError('Missing risk values')
            scores[f'{arm}_{seed}'] = values
    return scores,hashes


def run(experiment,output_dir):
    import mne
    started = time.perf_counter()
    root,output = Path(experiment).resolve(),Path(output_dir).resolve()
    if output.exists(): raise FileExistsError('Use a new audit directory')
    index = read(root/'index.json')
    if index['protocol']!=ForecastConfig().protocol() or tuple(index['evaluation_cases'])!=CASES:
        raise ValueError('Wrong cohort or protocol')
    if set(r['session_id'] for r in index['records'])!=set(CASES) or any(r['split'] not in ('train','validation') for r in index['records']):
        raise ValueError('Only frozen development cases permitted')
    frozen = read(root/'frozen_artifact_audit.json')['hashes']
    freeze_check(frozen)
    for path in (Path(__file__),Path(__file__).with_name('RECORD_SHIFT_AUDIT.md'),root/'verification.json',root/'runs.json'):
        frozen[str(path.resolve())] = sha256(path)
    audit_rows(index)
    raw_features = np.load(root/'features.npy',mmap_mode='r',allow_pickle=False)
    scaler = read(root/'scaler.json')
    z = (raw_features-np.array(scaler['mean']))/np.array(scaler['std'])
    endpoint = {k:np.full(len(index['rows']),np.nan) for k in QUALITY}
    endpoint['z5_fraction'] = np.mean(np.abs(z)>5,axis=(1,2))
    feature_summary = z.mean(axis=1)
    del z
    scores,score_hashes = load_scores(root,index)
    frozen.update(score_hashes)
    output.mkdir(parents=True,exist_ok=False)
    (output/'records').mkdir()
    save(output/'protocol.json',dict(timestamp_utc=datetime.now(timezone.utc).isoformat(),source_experiment=str(root),
        cases=CASES,record_count=len(index['records']),channels=ForecastConfig().channel_names,
        metrics=QUALITY,correlates=CORRELATES,models_trained=False,source_scores_modified=False,test_evaluated=False,
        unique_time_grid_seconds=5,unit_check='all selected channels: first/middle/last EDF data frame',
        diagnostic_not_clinical_thresholds=dict(abs_amplitude_uv=500,model_standardized_abs_z=5),
        input_hashes=frozen))
    records, train_logs, train_quality = [],{c:[] for c in CASES},{c:{k:[] for k in QUALITY} for c in CASES}
    origins, parsed, reconstructed = {},{},[]
    cache_error, unit_error = 0.,0.
    for ri,record in enumerate(index['records']):
        case = record['session_id']
        path = Path(record['raw_path'])
        header = edf_header(path)
        if case not in parsed:
            summary = path.parent/f'{case}-summary.txt'
            if sha256(summary)!=frozen[str(summary)]: raise ValueError('Summary changed')
            parsed[case] = parse_summary(summary)
        ann = parsed[case][path.name]
        stamp = verify_clock(header,ann)
        origins.setdefault(case,stamp)
        offset = (stamp-origins[case]).total_seconds()
        if offset!=record['start_sec'] or offset+header['duration_sec']!=record['end_sec'] or not header['size_matches']:
            raise ValueError('Independent record timing mismatch')
        reconstructed.extend(dict(subject_id=record['subject_id'],session_id=case,onset_sec=offset+a,offset_sec=offset+b) for a,b in ann['events'])
        picks,duplicates = select_channels(header,ForecastConfig().channel_names)
        if any(header['sample_rates'][p]!=FS for p in picks): raise ValueError('Wrong sampling rate')
        phase,eligible,supervised,bounds = grid_masks(index['rows'],ri,record['n_samples'])
        print(f'AUDIT_RECORD {ri+1}/{len(index["records"])} {record["record_id"]} unique_known_seconds={int(supervised.sum())*5}',flush=True)
        digital,scaling,frame_size,nframes = digital_edf(path,picks)
        with mne.io.read_raw_edf(path,preload=False,verbose='ERROR') as raw:
            samples = np.concatenate([np.arange(k*frame_size,(k+1)*frame_size) for k in sorted({0,nframes//2,nframes-1})])
            signal64 = raw.get_data(picks=picks,units='uV')
            error = float(np.max(np.abs(calibrate(digital[:,samples],scaling)-signal64[:,samples])))
            unit_error = max(unit_error,error)
            if error>1e-8 or not np.isfinite(signal64).all(): raise ValueError('Unit conversion/nonfinite EEG')
            for label,indices in duplicates.items():
                dups = raw.get_data(picks=indices,units='uV')
                if not np.all(dups==dups[0]): raise ValueError('Conflicting duplicate channels')
                del dups
        signal = signal64.astype(np.float32)
        del signal64
        filtered,warmup = apply_causal_bandpass(signal,FS)
        prefix,_ = apply_causal_bandpass(signal[:,:60*FS],FS)
        if warmup!=2*FS or not np.array_equal(prefix,filtered[:,:60*FS]): raise ValueError('Filter causality mismatch')
        logs,quality = window_metrics(filtered,digital,scaling,phase)
        minute_cache = {}
        for row_id,a,b in bounds:
            for minute,start in enumerate(range(a,b,12)):
                if start not in minute_cache: minute_cache[start] = summarize_minutes(logs[start:start+12])
                difference = float(np.max(np.abs(minute_cache[start]-raw_features[row_id,minute])))
                cache_error = max(cache_error,difference)
                if difference>2e-5: raise ValueError('Recomputed causal feature cache differs')
            for name in QUALITY:
                values = quality[name][a:b]
                endpoint[name][row_id] = float(np.mean(values) if name.endswith('fraction') else np.median(values))
        train_take = supervised if record['split']=='train' else np.zeros_like(supervised)
        if train_take.any():
            train_logs[case].append(logs[train_take])
            for name in QUALITY: train_quality[case][name].append(quality[name][train_take])
        ids = [i for i,_,_ in bounds]
        known = [i for i in ids if index['rows'][i]['target_observed']]
        # Descriptive record statistics use the union, never multiply the same
        # raw five-second window by the number of overlapping histories.
        stats = {}
        for name in QUALITY:
            selected = quality[name][supervised]
            stats[name] = None if not len(selected) else dict(mean=float(selected.mean()),median=float(np.median(selected)),
                p99=float(np.quantile(selected,.99)),max=float(selected.max()),
                per_channel_mean=selected.mean(0).tolist(),per_channel_median=np.median(selected,axis=0).tolist())
        log_median = np.median(logs[supervised],axis=0).tolist() if supervised.any() else None
        if eligible.any():
            positions = np.flatnonzero(eligible)
            snippets = positions[[0,len(positions)//2,-1]]
            raw_snippets = np.stack([signal[:,phase+p*BLOCK:phase+(p+1)*BLOCK] for p in snippets])
            filtered_snippets = np.stack([filtered[:,phase+p*BLOCK:phase+(p+1)*BLOCK] for p in snippets])
        else:
            snippets = np.array([],dtype=int)
            raw_snippets = filtered_snippets = np.empty((0,len(picks),BLOCK),np.float32)
        np.savez_compressed(output/'records'/f'{record["record_id"]}.npz',phase=np.array(phase),eligible=eligible,
            supervised=supervised,log_features=logs.astype(np.float32),
            snippet_start_seconds=(phase+snippets*BLOCK)/FS,raw_snippets=raw_snippets,filtered_snippets=filtered_snippets,
            **{k:v.astype(np.float32) for k,v in quality.items()})
        records.append(dict(record_id=record['record_id'],case=case,split=record['split'],start_sec=offset,
            end_sec=record['end_sec'],input_endpoints=len(ids),known_endpoints=len(known),
            positive=sum(index['rows'][i]['target']==1 for i in known),negative=sum(index['rows'][i]['target']==0 for i in known),
            unknown=len(ids)-len(known),unique_input_seconds=int(eligible.sum())*5,unique_known_input_seconds=int(supervised.sum())*5,
            quality=stats,log_feature_channel_median=log_median,
            original_scaler_z5_fraction=float(np.mean(endpoint['z5_fraction'][known])) if known else None,
            standardized_feature_centroid=np.median(feature_summary[known],axis=0).tolist() if known else None,
            risks={key:None if not known else dict(median=float(np.median(values[known])),min=float(np.min(values[known])),max=float(np.max(values[known]))) for key,values in scores.items()},
            unit_check_max_error_uv=error,duplicate_channels=duplicates))
        del signal,filtered,prefix,digital,logs,quality,minute_cache,raw_snippets,filtered_snippets
    if reconstructed!=index['events']: raise ValueError('Independent seizure catalog mismatch')
    if any(not np.isfinite(v).all() for v in endpoint.values()): raise ValueError('Missing endpoint metrics')
    baselines = {}
    for case in CASES:
        samples = np.concatenate(train_logs[case])
        baselines[case] = dict(unique_training_windows=len(samples),unique_training_seconds=len(samples)*5,
            log_feature_channel_median=np.median(samples,axis=0).tolist(),quality={})
        for name in QUALITY:
            values = np.concatenate(train_quality[case][name])
            baselines[case]['quality'][name] = dict(median=float(np.median(values)),q25=float(np.quantile(values,.25)),
                q75=float(np.quantile(values,.75)),p99=float(np.quantile(values,.99)),
                per_channel_median=np.median(values,axis=0).tolist())
    for record in records:
        if record['log_feature_channel_median'] is None: continue
        shifts = np.array(record['log_feature_channel_median'])-np.array(baselines[record['case']]['log_feature_channel_median'])
        record['log_shift_by_family'] = dict(zip(FAMILIES,np.median(shifts,axis=0).tolist()))
        record['log_shift_by_channel'] = shifts.tolist()
        if record['split']=='validation':
            others = [r for r in records if r['case']==record['case'] and r['split']=='train' and r['known_endpoints']]
            distances = [dict(record_id=r['record_id'],distance=float(np.sqrt(np.mean((np.array(record['standardized_feature_centroid'])-r['standardized_feature_centroid'])**2))),
                              positive=r['positive'],negative=r['negative']) for r in others]
            record['nearest_training_records'] = sorted(distances,key=lambda r:r['distance'])[:3]
    correlations = []
    for case in CASES:
        groups = ['pooled']+[r['record_id'] for r in records if r['case']==case and r['split']=='validation' and r['known_endpoints']]
        for group in groups:
            ids = [i for i,r in enumerate(index['rows']) if r['session_id']==case and r['split']=='validation' and r['target_observed']
                   and (group=='pooled' or r['record_id']==group)]
            for model,p in scores.items():
                correlations.append(dict(case=case,group=group,model=model,n=len(ids),
                    rho={name:safe_rho(endpoint[name][ids],p[ids]) for name in CORRELATES}))
    save(output/'records.json',records)
    save(output/'training_baselines.json',baselines)
    save(output/'correlations.json',correlations)
    np.savez_compressed(output/'endpoint_metrics.npz',row_ids=np.arange(len(index['rows'])),**endpoint)
    save(output/'independent_checks.json',dict(passed=True,records=len(records),channels_per_record=22,rows=len(index['rows']),
        independent_labels_match=True,independent_record_clocks_match=True,independent_event_catalog_match=True,
        unit_conversion_max_error_uv=unit_error,causal_feature_cache_max_error=cache_error,
        causal_prefix_checks=55,unique_input_seconds=sum(r['unique_input_seconds'] for r in records),
        unique_known_input_seconds=sum(r['unique_known_input_seconds'] for r in records),models_trained=False))
    make_plots(output,index,records,baselines,endpoint,scores)
    freeze_check(frozen)
    hashes = {str(p):sha256(p) for p in output.rglob('*') if p.is_file()}
    save(output/'integrity.json',dict(passed=True,input_hashes=frozen,output_hashes=hashes))
    save(output/'status.json',dict(stage='complete',seconds=time.perf_counter()-started,models_trained=False,test_evaluated=False))
    print('RECORD_SHIFT_AUDIT_COMPLETE',flush=True)


def make_plots(output,index,records,baselines,endpoint,scores):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    for case in CASES:
        used = [r for r in records if r['case']==case and r['known_endpoints']]
        values = np.array([[r['log_shift_by_family'][k] for k in FAMILIES] for r in used])
        fig,ax = plt.subplots(figsize=(9,max(5,len(used)*.24)))
        im = ax.imshow(values,aspect='auto',cmap='RdBu_r',vmin=-2,vmax=2)
        ax.set_xticks(range(7),FAMILIES)
        ax.set_yticks(range(len(used)),[r['record_id']+(' [VAL]' if r['split']=='validation' else '') for r in used],fontsize=8)
        ax.set_title(f'{case}: unique input-time median log shift vs training\nPositive means higher level; not an artifact diagnosis')
        fig.colorbar(im,ax=ax,label='Median across channels of log-feature shift')
        fig.tight_layout(); fig.savefig(output/f'{case}_feature_shift.png',dpi=160); plt.close(fig)
        selected = [r for r in records if r['case']==case and r['split']=='validation' and r['input_endpoints']]
        fig,axes = plt.subplots(4,len(selected),figsize=(6*len(selected),11),squeeze=False)
        for col,record in enumerate(selected):
            ids = [i for i,r in enumerate(index['rows']) if r['record_id']==record['record_id']]
            x = np.array([index['rows'][i]['endpoint_sec']-record['start_sec'] for i in ids])/60
            ax = axes[0,col]
            for arm,color in zip(ARMS,('tab:blue','tab:orange')):
                for seed in SEEDS:
                    ax.plot(x,scores[f'{arm}_{seed}'][ids],color=color,alpha=.6,lw=1,label=arm if seed==42 else None)
            labels = np.array([index['rows'][i]['target'] for i in ids])
            ax.scatter(x,labels,s=10,c='black',marker='x',label='target (-1=unknown)')
            ax.set_ylim(-1.1,1.1); ax.set_title(record['record_id']); ax.set_ylabel('Frozen risk / target')
            ax.legend(fontsize=7)
            for row,name in enumerate(('rms_uv','highfreq_ratio','rail_fraction'),1):
                ax = axes[row,col]
                ax.plot(x,endpoint[name][ids],color='tab:purple')
                ax.axhline(baselines[case]['quality'][name]['median'],color='gray',ls=':',label='unique train median')
                ax.set_ylabel(name+' (15-min input)'); ax.grid(alpha=.2)
            axes[-1,col].set_xlabel('Endpoint minutes from EDF start')
        fig.suptitle(f'{case}: no new training, all 3 seeds; separate panels preserve record gaps')
        fig.tight_layout(); fig.savefig(output/f'{case}_risk_quality.png',dpi=150); plt.close(fig)
        fig,axes = plt.subplots(len(selected),3,figsize=(13,3*len(selected)),squeeze=False)
        for row,record in enumerate(selected):
            with np.load(output/'records'/f'{record["record_id"]}.npz',allow_pickle=False) as data:
                for col,when in enumerate(('first','middle','last')):
                    ax=axes[row,col]
                    ax.plot(np.arange(BLOCK)/FS,data['raw_snippets'][col,0],label='raw',alpha=.6,lw=.7)
                    ax.plot(np.arange(BLOCK)/FS,data['filtered_snippets'][col,0],label='filtered',lw=.7)
                    ax.set_title(f'{record["record_id"]} {when}: {float(data["snippet_start_seconds"][col]):g}s',fontsize=9)
                    ax.set_ylabel('FP1-F7 (uV)'); ax.set_xlabel('Seconds'); ax.grid(alpha=.2)
        axes[0,0].legend(fontsize=8)
        fig.suptitle('Fixed first/middle/last eligible-input snippets; not selected by risk or appearance')
        fig.tight_layout(); fig.savefig(output/f'{case}_waveform_preview.png',dpi=150); plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment',required=True)
    parser.add_argument('--output-dir',required=True)
    args = parser.parse_args()
    run(args.experiment,args.output_dir)


if __name__=='__main__': main()
