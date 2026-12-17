"""Small real-EDF engineering test, NOT an accuracy experiment.

Uses only the first three chb01 records (including the first annotated seizure),
preserves gaps, and labels every record train to avoid pretending to have a test set.
No optimizer, checkpoint, clinical probability or classification metric is produced.
"""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd  # Initialize the numerical runtime before torch on this Windows setup.

from preprocessing.raw_audit import edf_header, parse_summary, sha256
from preprocessing._utils import apply_causal_bandpass
from .config import load_config
from .dataset import ForecastDataset, load_index
from .experiments import prepare_experiments
from .features import FeatureScaler


SELECTED = ('chb01_01.edf', 'chb01_02.edf', 'chb01_03.edf')


def clock_seconds(value):
    h, m, s = map(int, value.split(':'))
    if h < 0 or not 0 <= m < 60 or not 0 <= s < 60:
        raise ValueError('Invalid summary clock')
    return (h * 3600 + m * 60 + s) % 86400


def verify_clock(header, annotation):
    start = datetime.fromisoformat(header['start_iso'])
    actual = start.hour * 3600 + start.minute * 60 + start.second
    if actual != clock_seconds(annotation['start_clock']):
        raise ValueError('EDF and summary start clocks disagree')
    if (actual + header['duration_sec']) % 86400 != clock_seconds(annotation['end_clock']):
        raise ValueError('EDF sample duration and summary end clock disagree')
    if any(end > header['duration_sec'] for _, end in annotation['events']):
        raise ValueError('Seizure interval exceeds EDF duration')
    return start


def select_channels(header, channel_names):
    labels = [label.strip().upper() for label in header['labels']]
    picks, duplicates = [], {}
    for name in channel_names:
        indices = [i for i, label in enumerate(labels) if label == name]
        if not indices:
            raise ValueError(f'Missing channel: {name}; no interpolation or zero filling')
        for i in indices:
            if header['units'][i].lower() not in {'uv', 'µv', 'μv'}:
                raise ValueError(f'Unexpected physical unit for {name}: {header["units"][i]}')
        picks.append(indices[0])
        if len(indices) > 1:
            duplicates[name] = indices
    return picks, duplicates


def run(root, config_path, audit_path, output):
    import mne
    import torch
    from .models import LongContextForecaster

    root, output = Path(root).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError(f'Refusing to overwrite: {output}')
    config = load_config(config_path)
    if (config.history_minutes, config.horizon_minutes, config.endpoint_stride_seconds) != (15, 15, 30):
        raise ValueError('This first-step test expects the agreed 15/15-minute, 30-second protocol')
    audit = json.loads(Path(audit_path).read_text(encoding='utf-8'))
    if Path(audit['root']).resolve() != root:
        raise ValueError('Audit belongs to a different dataset directory')
    required = ['chb01/chb01-summary.txt', 'RECORDS-WITH-SEIZURES'] + ['chb01/' + name for name in SELECTED]
    hashes = {line.split(maxsplit=1)[1].lstrip('*'): line.split(maxsplit=1)[0]
              for line in (root / 'SHA256SUMS.txt').read_text().splitlines()}
    for name in required:
        if name not in audit['sha256_verified'] or sha256(root / name) != hashes[name]:
            raise ValueError(f'Smoke input not verified / changed since audit: {name}')
    summary = parse_summary(root / 'chb01/chb01-summary.txt')
    # Keep the smoke at the beginning of the case: no unknown preceding postictal context.
    if tuple(summary)[:3] != SELECTED:
        raise ValueError('The selected records are not the first three in the case summary')
    with_seizures = set((root / 'RECORDS-WITH-SEIZURES').read_text().splitlines())
    output.mkdir(parents=True, exist_ok=False)
    (output / 'signals').mkdir()
    records, events, diagnostics = [], [], []
    origin, previous_end = None, None
    for name in SELECTED:
        path = root / 'chb01' / name
        header, annotation = edf_header(path), summary[name]
        if not header['size_matches']:
            raise ValueError(f'EDF size/header disagreement: {name}')
        start_date = verify_clock(header, annotation)
        origin = start_date if origin is None else origin
        start_sec = (start_date - origin).total_seconds()
        if start_sec < 0 or (previous_end is not None and start_sec < previous_end):
            raise ValueError('EDF dates imply reversed or overlapping records')
        if bool(annotation['events']) != ('chb01/' + name in with_seizures):
            raise ValueError('Summary and RECORDS-WITH-SEIZURES disagree')
        picks, duplicates = select_channels(header, config.channel_names)
        if any(header['sample_rates'][i] != config.sample_rate for i in picks):
            raise ValueError('Unexpected sample rate; no automatic resampling')
        print(f'Smoke: read / filter {name}', flush=True)
        raw = mne.io.read_raw_edf(path, preload=False, verbose='ERROR')
        try:
            if len(raw.ch_names) != len(header['labels']) or raw.n_times != header['samples_per_channel'][picks[0]]:
                raise ValueError('MNE/header shape disagreement')
            duplicate_checks = {}
            for label, indices in duplicates.items():
                samples = raw.get_data(picks=indices, units='uV')
                identical = bool(np.all(samples == samples[0]))
                duplicate_checks[label] = dict(indices=indices, identical_over_full_record=identical)
                if not identical:
                    raise ValueError(f'Ambiguous duplicate channel {label}; requires montage review')
            # Units come from EDF/MNE, never from future samples or max amplitude.
            signal = raw.get_data(picks=picks, units='uV').astype(np.float32)
        finally:
            raw.close()
        if not np.isfinite(signal).all():
            raise ValueError('Nonfinite raw EEG')
        filtered, warmup = apply_causal_bandpass(signal, config.sample_rate, low=0.5, high=45., order=4)
        if warmup != round(config.filter_warmup_seconds * config.sample_rate):
            raise ValueError('Legacy filter warmup differs from configured exclusion')
        prefix_samples = config.sample_rate * 60
        prefix, _ = apply_causal_bandpass(signal[:, :prefix_samples], config.sample_rate, low=0.5, high=45., order=4)
        prefix_error = float(np.max(np.abs(filtered[:, :prefix_samples] - prefix)))
        if prefix_error != 0 or not np.isfinite(filtered).all():
            raise ValueError('Causal prefix invariance or finite-signal check failed')
        destination = output / 'signals' / (path.stem + '.npy')
        np.save(destination, filtered, allow_pickle=False)
        records.append(dict(subject_id='subject_01', session_id='chb01', record_id=path.stem,
                            signal_path='signals/' + destination.name, start_sec=start_sec,
                            sample_rate=config.sample_rate, channel_names=json.dumps(config.channel_names),
                            signal_unit='uV', causal_filter_verified=True, annotation_complete=True, split='train'))
        for onset, offset in annotation['events']:
            events.append(dict(subject_id='subject_01', session_id='chb01',
                               onset_sec=start_sec + onset, offset_sec=start_sec + offset))
        diagnostics.append(dict(record=name, start_sec=start_sec, duration_sec=header['duration_sec'],
                                gap_before_sec=None if previous_end is None else start_sec - previous_end,
                                raw_shape=list(signal.shape), signal_unit='uV',
                                raw_abs_max_uv=float(np.abs(signal).max()),
                                filtered_abs_max_uv=float(np.abs(filtered).max()),
                                filtered_rms_per_channel_uv=np.sqrt(np.mean(filtered.astype(np.float64)**2, axis=1)).tolist(),
                                fraction_above_500uv=float(np.mean(np.abs(filtered) > 500)),
                                duplicate_channels=duplicate_checks, source_sha256=sha256(path),
                                filter_prefix_max_error_uv=prefix_error, warmup_excluded_seconds=warmup / config.sample_rate))
        previous_end = start_sec + header['duration_sec']
        del signal, filtered, prefix
    pd.DataFrame(records).to_csv(output / 'records.csv', index=False)
    pd.DataFrame(events, columns=['subject_id', 'session_id', 'onset_sec', 'offset_sec']).to_csv(output / 'events.csv', index=False)
    experiment = prepare_experiments(config, output / 'records.csv', output / 'events.csv', output / 'horizons')
    indices = {h: json.loads((output / f'horizons/horizon_{h}/index.json').read_text()) for h in (15, 30, 60)}
    index = load_index(output / 'horizons/horizon_15/index.json', config)
    if any(len(row['segments']) != 1 for row in index['rows']):
        raise ValueError('Smoke inputs unexpectedly bridged a physical record gap')
    for row in index['rows']:
        if row['target_observed']:
            expected = int(any(row['endpoint_sec'] < e['onset_sec'] <= row['forecast_end_sec'] for e in events))
            if row['target'] != expected:
                raise ValueError('Endpoint/event target mismatch')
    dataset = ForecastDataset(index, config, 'train')
    # Validate EVERY eligible input/feature; no resampling or selective accuracy report.
    print(f'Smoke: check {len(dataset)} observed 15-minute inputs and fit train-only feature scaler', flush=True)
    scaler = FeatureScaler.fit(dataset.power_features(i) for i in range(len(dataset)))
    dataset.scaler = scaler
    selected = [next(i for i, row_id in enumerate(dataset.row_ids) if index['rows'][row_id]['target'] == target)
                for target in (0, 1)]
    samples = [dataset[i] for i in selected]
    windows = torch.stack([s['windows'] for s in samples])
    power = torch.stack([s['power'] for s in samples])
    target = torch.stack([s['target'] for s in samples])
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.set_num_threads(4)
    torch.manual_seed(config.seed)
    model = LongContextForecaster(config).to(device).train()
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    timer = time.perf_counter()
    # A gradient-flow check, no optimizer step and no trained prediction saved.
    model.zero_grad(set_to_none=True)
    logits = model(windows.to(device), power.to(device))
    loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, target.to(device))
    loss.backward()
    if device.type == 'cuda':
        torch.cuda.synchronize()
    branches = {'morphology_encoder': model.encoder, 'power_projection': model.power_projection,
                'temporal_network': model.tcn, 'risk_head': model.head}
    gradients = {name: dict(finite=all(bool(torch.isfinite(p.grad).all()) for p in module.parameters() if p.grad is not None),
                            absolute_sum=sum(float(p.grad.abs().sum().item()) for p in module.parameters() if p.grad is not None))
                 for name, module in branches.items()}
    if not torch.isfinite(logits).all() or any(not g['finite'] or g['absolute_sum'] <= 0 for g in gradients.values()):
        raise ValueError('Nonfinite output or missing branch gradient')
    model_check = dict(device=str(device), device_name=torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU',
                       windows_shape=list(windows.shape), power_shape=list(power.shape), logits_shape=list(logits.shape),
                       finite_forward_backward=True, gradient_checks=gradients,
                       elapsed_seconds=time.perf_counter() - timer,
                       cuda_peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20 if device.type == 'cuda' else None,
                       optimizer_steps=0, probability_calibrated=False, accuracy_evaluated=False)
    result = dict(created_at=datetime.now(timezone.utc).isoformat(), purpose='engineering_smoke_not_predictive_evaluation',
                  raw_audit_path=str(Path(audit_path).resolve()), config=config.to_dict(),
                  runtime=dict(mne=mne.__version__, numpy=np.__version__, torch=torch.__version__),
                  records=diagnostics, coverage={h: idx['coverage']['totals'] for h, idx in indices.items()},
                  index_audit=index['audit'], model_check=model_check,
                  all_histories_within_one_record=True, endpoint_labels_checked=True,
                  training_performed=False, held_out_evaluation_performed=False,
                  warnings=experiment['warnings'])
    (output / 'scaler_smoke_only.json').write_text(json.dumps(scaler.to_dict()), encoding='utf-8')
    (output / 'smoke_result.json').write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    plot_timeline(indices, output / 'timeline.png')
    report = make_report(audit, result)
    (output / 'REPORT.md').write_text(report, encoding='utf-8')
    print(json.dumps({'coverage': result['coverage'], 'model_check': model_check}, indent=2))
    return result


def plot_timeline(indices, destination):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(3, 1, figsize=(12, 6), sharex=True, constrained_layout=True)
    colors = {-1: '#a2a7af', 0: '#2a78ae', 1: '#e29322'}
    for ax, (horizon, index) in zip(axes, indices.items()):
        for record in index['records']:
            ax.axvspan(record['start_sec'] / 60, record['end_sec'] / 60, color='#edf1f5', zorder=0)
        for target, label in [(-1, 'Future unknown'), (0, 'Observed negative'), (1, 'Observed positive')]:
            times = [r['endpoint_sec'] / 60 for r in index['rows'] if r['target'] == target]
            ax.scatter(times, [target] * len(times), s=12, color=colors[target], label=label)
        for event in index['events']:
            ax.axvline(event['onset_sec'] / 60, color='#b22632', linewidth=1.3, label='Seizure onset')
        ax.set_yticks([-1, 0, 1], ['Unknown', 'Negative', 'Positive'])
        ax.set_title(f'Past 15 min -> next {horizon} min | endpoint labels, NOT model predictions', fontsize=10)
        ax.grid(axis='x', alpha=.2)
    axes[0].legend(loc='upper left', ncol=4, fontsize=8)
    axes[-1].set_xlabel('Minutes since start of chb01_01 (actual inter-record gaps preserved)')
    fig.savefig(destination, dpi=150)
    plt.close(fig)


def make_report(audit, result):
    lines = ['# CHB-MIT 第一步实测：原始数据审计与长窗口冒烟测试', '',
             '本报告不报告 Accuracy/AUC，不证明发作可预测；只验证真实 EDF 能否正确进入现有网络。', '',
             '## 数据下载检查', '',
             f'- 本地 RECORDS / SHA256 清单：{audit["expected_edf_count"]} 个 EDF；实际 {audit["present_edf_count"]} 个。',
             f'- 缺少 {len(audit["missing_edf"])} 个 EDF，其中 {len(audit["missing_seizure_edf"])} 个列在含发作清单中。',
             f'- {len(audit["sha256_verified"])} 个现有清单文件 SHA256 匹配；不匹配 {len(audit["sha256_mismatch"])} 个。',
             '- 哈希对照的是本地下载的官方格式清单，不是独立认证。缺失文件不可当作无发作时间。',
             f'- EDF 头/文件长度异常：{audit["edf_size_mismatches"]}。若哈希匹配，应单独核查源文件结构，不能直接认定下载损坏。', '',
             '## 小范围实测', '',
             '- 只用 chb01_01、chb01_02、chb01_03：3 小时、1 个独立标注发作。全部标为 train，仅供工程检查。',
             '- 读取显式使用 MNE 微伏单位，不根据整文件最大幅度猜单位。保留 22 通道的原始幅度尺度。',
             '- 同名 T8-P8 的两列逐样本一致后，取第一列，映射保留在 JSON 中。',
             '- 复用现有 0.5–45 Hz Butterworth SOS 单向滤波；每文件重置状态，前 2 秒不进入历史输入。',
             '- 前 60 秒单独滤波与整文件滤波的相同前缀完全一致。此项检验因果性，不证明 2 秒瞬态设置最优。',
             '- 文件间隙保留；未插值、未跨缺口拼接、未把未知未来标为负类。', '',
             '| 未来时域 | 输入有效端点 | 标签可评估 | 正例 | 负例 | 未来未知 | 有预测机会的独立发作 |',
             '|---|---:|---:|---:|---:|---:|---:|']
    for horizon, c in result['coverage'].items():
        lines.append(f'| {horizon} 分钟 | {c["input_endpoint_count"]} | {c["observed_endpoint_count"]} | '
                     f'{c["positive_endpoint_count"]} | {c["negative_endpoint_count"]} | '
                     f'{c["censored_endpoint_count"]} | {c["events_with_observed_positive_endpoint"]} |')
    check = result['model_check']
    lines += ['', '以上端点高度重叠，不能当作独立样本或独立发作。60 分钟未来覆盖不足不是模型失败。', '',
              '## 网络接口检查', '',
              f'- 设备：{check["device_name"]}。两个真实样本（一个正例、一个负例），波形张量 {check["windows_shape"]}，功率张量 {check["power_shape"]}。',
              '- 实测前向与反向传播均为有限值；形态、功率、TCN、风险头均有非零梯度。',
              f'- 本次前向+反向耗时 {check["elapsed_seconds"]:.2f} 秒；峰值 Torch 已分配显存 {check["cuda_peak_allocated_mib"]} MiB（不是总显存占用或稳态训练测速）。',
              '- 优化器更新 0 次；没有训练 checkpoint，没有输出随机网络风险作为结果，也没有概率校准或独立验证。', '',
              '## 下一步', '',
              '1. 先补齐缺失 EDF，复查长度异常记录；本次不自动重新下载或覆盖原文件。',
              '2. 固定少量真实长窗口与标签做过拟合测试，检查能否降低训练损失；这仍不是泛化性能。',
              '3. 再准备患者互斥的训练/验证/测试小队列，比较基线并评估 AP、Brier、事件级报警；不要用本次单患者数据报告独立准确率。', '',
              '![Endpoint coverage](timeline.png)', '',
              '单位 API 参考：https://mne.tools/1.10/generated/mne.io.Raw.html#mne.io.Raw.get_data',
              '数据源：https://physionet.org/content/chbmit/1.0.0/', '']
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', required=True)
    parser.add_argument('--config', required=True)
    parser.add_argument('--audit', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    run(args.root, args.config, args.audit, args.output)


if __name__ == '__main__':
    main()
