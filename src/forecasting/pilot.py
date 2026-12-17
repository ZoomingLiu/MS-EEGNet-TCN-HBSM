"""Small preregistered patient-disjoint comparison, not a full LOSO evaluation.

Preparation uses only annotation/availability checks. Once fitting starts, the case
allocation, record prefix, network budget and logistic baseline are frozen. No test
metric is computed until both models have been fitted and the network selected by
validation Brier. No diagnostic overfit checkpoint is reused.
"""

import argparse
from collections import Counter
from dataclasses import replace
from datetime import datetime, timezone
import json
from pathlib import Path
import time
import warnings

import numpy as np
import pandas as pd
import torch

from preprocessing._utils import apply_causal_bandpass
from preprocessing.raw_audit import edf_header, parse_summary, sha256
from .config import load_config
from .dataset import ForecastDataset
from .edf_smoke import select_channels, verify_clock
from .metrics import probability_metrics, calibration_bins
from .prepare import prepare, file_sha256
from .predict import predict
from .train import train, write_json


CASE_SPLITS = {'chb01': 'train', 'chb03': 'train', 'chb17': 'train',
               'chb08': 'validation', 'chb14': 'test', 'chb20': 'test'}


def subject_for(case):
    return 'subject_01' if case in {'chb01', 'chb21'} else 'subject_' + case[3:]


def validate_splits(case_splits):
    subjects = {}
    for case, split in case_splits.items():
        if split not in {'train', 'validation', 'test'}:
            raise ValueError('Unknown split')
        subject = subject_for(case)
        if subject in subjects and subjects[subject] != split:
            raise ValueError('Patient leakage across splits, including chb01/chb21')
        subjects[subject] = split
    if set(subjects.values()) != {'train', 'validation', 'test'}:
        raise ValueError('Need three patient-disjoint splits')
    return subjects


def plan_cohort(root, config, case_splits=CASE_SPLITS, prefix_records=8):
    """Freeze metadata-only selection BEFORE fitting or inspecting any model score."""
    root = Path(root).resolve()
    validate_splits(case_splits)
    manifest = {line.split(maxsplit=1)[1].lstrip('*'): line.split(maxsplit=1)[0]
                for line in (root / 'SHA256SUMS.txt').read_text().splitlines()}
    with_seizures = {line.strip() for line in (root / 'RECORDS-WITH-SEIZURES').read_text().splitlines() if line.strip()}
    if sha256(root / 'RECORDS-WITH-SEIZURES') != manifest['RECORDS-WITH-SEIZURES']:
        raise ValueError('Seizure-record manifest checksum mismatch')
    records, missing, summary_hashes = [], [], {}
    for case, split in case_splits.items():
        summary_name = f'{case}/{case}-summary.txt'
        digest = sha256(root / summary_name)
        if digest != manifest[summary_name]:
            raise ValueError('Summary checksum mismatch: ' + case)
        summary_hashes[case] = digest
        summary = parse_summary(root / summary_name)
        names = list(summary)[:prefix_records]
        if len(names) != prefix_records or not (root / case / names[0]).is_file():
            raise ValueError('Cannot verify the fixed prefix origin: ' + case)
        origin = datetime.fromisoformat(edf_header(root / case / names[0])['start_iso'])
        previous_end = None
        for ordinal, name in enumerate(names):
            annotation, rel = summary[name], case + '/' + name
            if bool(annotation['events']) != (rel in with_seizures):
                raise ValueError('Summary/seizure list disagreement: ' + rel)
            path = root / rel
            if not path.is_file():
                missing.append(dict(source=rel, split=split, prefix_position=ordinal + 1,
                                    reason='missing_no_replacement', summary_events=annotation['events']))
                if annotation['events']:
                    raise ValueError('Missing seizure record would lose postictal context: ' + rel)
                continue
            header = edf_header(path)
            if not header['size_matches']:
                raise ValueError('EDF header/size mismatch: ' + rel)
            date = verify_clock(header, annotation)
            start = (date - origin).total_seconds()
            if start < 0 or (previous_end is not None and start < previous_end):
                raise ValueError('Reversed or overlapping record dates: ' + rel)
            picks, duplicates = select_channels(header, config.channel_names)
            if any(header['sample_rates'][i] != config.sample_rate for i in picks):
                raise ValueError('Unexpected EEG sample rate: ' + rel)
            digest = sha256(path)
            if digest != manifest[rel]:
                raise ValueError('Source EDF checksum mismatch: ' + rel)
            stat = path.stat()
            records.append(dict(source=rel, case=case, subject_id=subject_for(case), split=split,
                                prefix_position=ordinal + 1, start_sec=start, duration_sec=header['duration_sec'],
                                gap_before_sec=None if previous_end is None else start - previous_end,
                                picks=picks, duplicate_channels=duplicates, events=annotation['events'],
                                sha256=digest, file_size=stat.st_size, mtime_ns=stat.st_mtime_ns))
            previous_end = start + header['duration_sec']
    return dict(root=str(root), case_splits=case_splits, prefix_records=prefix_records, records=records,
                missing=missing, summary_sha256=summary_hashes, manifest_sha256=sha256(root / 'SHA256SUMS.txt'),
                selection_note='Convenience pilot chosen using availability and event coverage, not model outcomes; not representative sampling.')


def preprocess(plan, config, output):
    import mne
    output = Path(output)
    root = Path(plan['root'])
    signals = output / 'signals'
    signals.mkdir(parents=True, exist_ok=False)
    catalog, events, quality = [], [], []
    for number, item in enumerate(plan['records'], 1):
        path = root / item['source']
        stat = path.stat()
        if (stat.st_size, stat.st_mtime_ns) != (item['file_size'], item['mtime_ns']):
            raise ValueError('Source changed after preregistration: ' + item['source'])
        print(f'PREPROCESS {number}/{len(plan["records"])} {item["source"]}', flush=True)
        raw = mne.io.read_raw_edf(path, preload=False, verbose='ERROR')
        try:
            if raw.info['sfreq'] != config.sample_rate or raw.n_times / config.sample_rate != item['duration_sec']:
                raise ValueError('MNE/header duration mismatch')
            for label, indices in item['duplicate_channels'].items():
                data = raw.get_data(picks=indices, units='uV')
                if not np.all(data == data[0]):
                    raise ValueError(f'Ambiguous duplicate {label} in {item["source"]}')
                del data
            signal = raw.get_data(picks=item['picks'], units='uV').astype(np.float32)
        finally:
            raw.close()
        if not np.isfinite(signal).all():
            raise ValueError('Nonfinite raw signal')
        filtered, warmup = apply_causal_bandpass(signal, config.sample_rate)
        prefix, _ = apply_causal_bandpass(signal[:, :60 * config.sample_rate], config.sample_rate)
        if (warmup != round(config.filter_warmup_seconds * config.sample_rate)
                or not np.array_equal(prefix, filtered[:, :60 * config.sample_rate])
                or not np.isfinite(filtered).all()):
            raise ValueError('Filtering contract failure')
        destination = signals / (path.stem + '.npy')
        np.save(destination, filtered, allow_pickle=False)
        catalog.append(dict(subject_id=item['subject_id'], session_id=item['case'], record_id=path.stem,
                            signal_path='signals/' + destination.name, start_sec=item['start_sec'],
                            sample_rate=config.sample_rate, channel_names=json.dumps(config.channel_names),
                            signal_unit='uV', causal_filter_verified=True, annotation_complete=True, split=item['split']))
        events.extend(dict(subject_id=item['subject_id'], session_id=item['case'],
                           onset_sec=item['start_sec'] + onset, offset_sec=item['start_sec'] + offset)
                      for onset, offset in item['events'])
        quality.append(dict(source=item['source'], filtered_peak_uv=float(np.abs(filtered).max()),
                            fraction_abs_above_500uv=float(np.mean(np.abs(filtered) > 500)),
                            flat_channels_exact=int(np.sum(np.ptp(filtered[:, warmup:], axis=1) == 0)),
                            finite=True, prefix_filter_exact=True, duplicate_channels_verified=list(item['duplicate_channels'])))
        if quality[-1]['flat_channels_exact']:
            raise ValueError('Exact flat channel: review before training')
        del signal, filtered, prefix
    pd.DataFrame(catalog).to_csv(output / 'records.csv', index=False)
    pd.DataFrame(events, columns=['subject_id', 'session_id', 'onset_sec', 'offset_sec']).to_csv(output / 'events.csv', index=False)
    write_json(output / 'signal_quality.json', quality)
    index = prepare(output / 'records.csv', output / 'events.csv', output / 'index.json', config)
    write_json(output / 'coverage.json', index['coverage'])
    if index['coverage']['subjects_in_multiple_splits']:
        raise ValueError('Patient leakage in prepared catalog')
    for split in ('train', 'validation', 'test'):
        labels = {r['target'] for r in index['rows'] if r['split'] == split and r['target_observed']}
        if labels != {0, 1}:
            raise ValueError('Both classes required at split level: ' + split)
    return index


def summarize_power(minutes):
    """Mean, std, linear trend across past minutes of per-minute mean log features.

Includes RMS, line length and five bands; no endpoint/subject/event metadata.
There are channels*7*3 coefficients (462 with 22 channels).
"""
    x = np.asarray(minutes, dtype=np.float64)
    if x.ndim != 2 or len(x) < 2 or x.shape[1] % 3 or not np.isfinite(x).all():
        raise ValueError('Need finite [minutes,3*channels*7] power features')
    values = x[:, :x.shape[1] // 3]
    t = np.arange(len(values), dtype=float)
    t -= t.mean()
    slope = (values * t[:, None]).sum(axis=0) / (t * t).sum()
    return np.concatenate([values.mean(axis=0), values.std(axis=0), slope]).astype(np.float64)


def extract_baseline_features(index, config):
    result = {}
    for split in ('train', 'validation', 'test'):
        dataset = ForecastDataset(index, config, split, observed_only=False)
        rows = [index['rows'][i] for i in dataset.row_ids]
        features = []
        for i in range(len(dataset)):
            features.append(summarize_power(dataset.power_features(i)))
            if i % 100 == 0:
                print(f'FEATURES {split} {i + 1}/{len(dataset)}', flush=True)
        result[split] = dict(features=np.stack(features), rows=rows)
    return result


def assess(rows, scores, prevalence):
    observed = np.asarray([r['target_observed'] for r in rows], dtype=bool)
    y = np.asarray([r['target'] for r in rows])[observed]
    p = np.asarray(scores)[observed]
    metrics = probability_metrics(y, p, prevalence)
    by_subject = []
    for subject in sorted({r['subject_id'] for r in rows}):
        take = np.asarray([r['subject_id'] == subject and r['target_observed'] for r in rows])
        if take.any():
            by_subject.append({'subject_id': subject, **probability_metrics(
                np.asarray([r['target'] for r in rows])[take], np.asarray(scores)[take], prevalence)})
    return dict(endpoint_metrics=metrics, per_subject_metrics=by_subject,
                reliability_bins=calibration_bins(y, p), observed_count=int(observed.sum()),
                censored_count=int((~observed).sum()), probability_calibrated=False)


def fit_baseline(training):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.exceptions import ConvergenceWarning
    if not training['rows'] or any(r['split'] != 'train' for r in training['rows']):
        raise ValueError('Baseline fitting requires training patients only')
    observed = np.asarray([r['target_observed'] for r in training['rows']], dtype=bool)
    labels = np.asarray([r['target'] for r in training['rows']])[observed]
    if set(labels.tolist()) != {0, 1}:
        raise ValueError('Baseline training requires both observed classes')
    scaler = StandardScaler().fit(training['features'][observed])
    model = LogisticRegression(C=1., solver='lbfgs', max_iter=1000, class_weight=None, random_state=42)
    with warnings.catch_warnings():
        warnings.simplefilter('error', ConvergenceWarning)
        model.fit(scaler.transform(training['features'][observed]), labels)
    return model, scaler, float(labels.mean())


def comparison_report(output, index, baseline_results, neural_results, history, elapsed):
    output = Path(output)
    coverage = index['coverage']['by_subject']
    rows = []
    for split in ('validation', 'test'):
        for model, scores in baseline_results[split].items():
            rows.append(dict(split=split, model=model, **scores['endpoint_metrics']))
        rows.append(dict(split=split, model='long_context_network', **neural_results[split]['endpoint_metrics']))
    write_json(output / 'comparison.json', rows)
    pd.DataFrame(rows).to_csv(output / 'comparison.csv', index=False)
    lines = ['# 多患者小规模独立验证', '',
             '这是固定子集、固定患者划分的探索性 pilot，不是完整 LOSO 或临床验证。', '',
             '## 冻结协议', '',
             '- 训练 chb01/chb03/chb17；验证 chb08；测试 chb14/chb20。chb01/chb21 按同一患者身份检查。',
             '- 每 case 取 summary 最前 8 份记录，缺失槽位不补位；病例选择参考可用性和标注覆盖，不代表随机人群抽样。',
             '- 过去 15 分钟 → 未来 15 分钟，每 30 秒输出；真实缺口不填补，未知未来不标负类。',
             '- 训练/评价不重采样、不加类别权重；所有 scaler 只用训练患者的可观察端点。',
             '- 常数基线 = 训练集阳性率；逻辑回归 = 15 分钟功率/RMS/线长的均值、标准差、趋势，固定 C=1。',
             '- 网络保留正式双分支结构与默认学习率/dropout；最多 8 轮、耐心 3 轮，按验证 Brier 选择。',
             '- 测试集仅在两模型与网络 checkpoint 固定后评估一次，不根据结果重新训练或改阈值。', '',
             '## 数据覆盖', '',
             '| 划分 | 患者 | 小时 | 标签已知端点 | 正例 | 负例 | 未知 | 标注发作 | 有可评估机会的发作 |',
             '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in coverage:
        lines.append(f'| {r["split"]} | {r["subject_id"]} | {r["recorded_hours"]:.2f} | {r["observed_endpoint_count"]} | '
                     f'{r["positive_endpoint_count"]} | {r["negative_endpoint_count"]} | {r["censored_endpoint_count"]} | '
                     f'{r["catalog_event_count"]} | {r["events_with_observed_positive_endpoint"]} |')
    lines += ['', '有预测机会的发作数不是成功检出数；相邻端点高度重叠。', '', '## 相同测试端点上的结果', '',
              '| 模型 | AP↑ | ROC-AUC↑ | Brier↓ | Brier skill↑ | Log loss↓ | Accuracy@0.5（辅助） |',
              '|---|---:|---:|---:|---:|---:|---:|']
    for r in rows:
        if r['split'] == 'test':
            lines.append(f'| {r["model"]} | {r["average_precision"]:.4f} | {r["roc_auc"]:.4f} | '
                         f'{r["brier"]:.4f} | {r["brier_skill_score"]:.4f} | {r["log_loss"]:.4f} | {r["accuracy_at_0_5"]:.2%} |')
    lines += ['', 'Brier skill 相对“训练阳性率常数基线”，负值表示更差。', '', '## 逐测试患者', '',
              '| 患者 | 模型 | 正例/端点 | AP | ROC-AUC | Brier |', '|---|---|---:|---:|---:|---:|']
    items = {**baseline_results['test'], 'long_context_network': neural_results['test']}
    fmt = lambda x: '不可计算' if x is None else f'{x:.4f}'
    for model, result in items.items():
        for r in result['per_subject_metrics']:
            lines.append(f'| {r["subject_id"]} | {model} | {r["positive_count"]}/{r["n"]} | '
                         f'{fmt(r["average_precision"])} | {fmt(r["roc_auc"])} | {r["brier"]:.4f} |')
    lines += ['', '无阳性患者不能计算 ROC-AUC/AP；不能把它解释为 0 分或漏报所有发作。', '', '## 结论边界', '',
              '- 这是新患者上的端点结果，不是训练集记忆成绩。它仍只有两个测试患者，不能据此声称统计显著优越。',
              '- 报告病例选择、缺失文件、无法预测的发作，以及未知标签；不能只看可评估子集而忽略系统覆盖率。',
              '- 神经网络最多 8 轮，结果是短预算试验，不证明该架构的最佳可能表现。',
              '- 未做独立概率校准、报警持续时间/阈值选择、HSMM/BOCPD 或事件级误报/提前量评估。',
              '- 本版信号质量检查只覆盖单位、有限值、重复导联、完全平直及幅度统计，不代表伪影已被去除。',
              '- 测试分数不得作为后续调参依据；若据此改方案，这两名患者应视为已用于开发。',
              f'- 本轮包含预处理、特征、训练和评价的总耗时：{elapsed / 60:.1f} 分钟。', '',
              '![Comparison](comparison.png)', '']
    (output / 'REPORT.md').write_text('\n'.join(lines), encoding='utf-8')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    test = [r for r in rows if r['split'] == 'test']
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), constrained_layout=True)
    labels = ['Constant', 'Logistic', 'Network']
    for ax, key, title in zip(axes, ['average_precision', 'roc_auc', 'brier'],
                              ['AP (higher is better)', 'ROC-AUC (higher is better)', 'Brier (lower is better)']):
        values = [r[key] for r in test]
        ax.bar(labels, values, color=['#969ca7', '#4694aa', '#d49640'])
        ax.set_title(title)
        ax.set_ylim(0, max(values) * 1.2 + .015)
        for i, value in enumerate(values):
            ax.text(i, value, f'{value:.3f}', ha='center', va='bottom')
    fig.suptitle('Exploratory patient-disjoint pilot: same observed test endpoints, uncalibrated')
    fig.savefig(output / 'comparison.png', dpi=150)
    plt.close(fig)
    return rows


def run(root, config_path, output_dir):
    import sklearn
    output = Path(output_dir).resolve()
    if output.exists():
        raise FileExistsError('Use a new pilot directory; no automatic retraining on test outcomes')
    original = load_config(config_path)
    config = replace(original, epochs=8, patience=3, device='cuda', seed=42, num_workers=0)
    if (config.history_minutes, config.horizon_minutes, config.endpoint_stride_seconds) != (15, 15, 30):
        raise ValueError('Pilot is specified for the frozen 15/15/30 protocol')
    if config.freeze_encoder or config.encoder_checkpoint or config.branches != 'both':
        raise ValueError('Pilot requires the fresh dual-branch model, not diagnostic/pretrained weights')
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    started = time.perf_counter()
    plan = plan_cohort(root, config)
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / 'cohort_plan.json', plan)
    write_json(output / 'protocol_before_training.json', dict(
        timestamp_utc=datetime.now(timezone.utc).isoformat(), case_splits=CASE_SPLITS,
        record_prefix_count=8, config=config.to_dict(), primary_selection_metric='validation_brier',
        baseline=dict(type='StandardScaler + LogisticRegression', C=1., max_iter=1000, class_weight=None),
        test_usage='one evaluation only after fitting/model selection', clinical_validation=False,
        config_sha256=file_sha256(config_path),
        source_sha256={name: file_sha256(Path(__file__).with_name(name)) for name in
                       ('pilot.py', 'train.py', 'predict.py', 'models.py', 'features.py', 'prepare.py', 'metrics.py')},
        runtime=dict(torch=str(torch.__version__), numpy=np.__version__, sklearn=sklearn.__version__)))
    write_json(output / 'status.json', {'stage': 'preprocessing', 'test_evaluated': False})
    index = preprocess(plan, config, output / 'data')
    print('COVERAGE ' + json.dumps(index['coverage']['by_subject']), flush=True)
    write_json(output / 'status.json', {'stage': 'baseline_features', 'test_evaluated': False})
    features = extract_baseline_features(index, config)
    linear, linear_scaler, prevalence = fit_baseline(features['train'])
    write_json(output / 'baseline_fitted_train_only.json', dict(
        coefficients=linear.coef_.tolist(), intercept=linear.intercept_.tolist(),
        scaler_mean=linear_scaler.mean_.tolist(), scaler_scale=linear_scaler.scale_.tolist(),
        training_prevalence=prevalence, feature_semantics='mean/std/slope of past-minute mean log RMS/line length/bandpower',
        n_iter=linear.n_iter_.tolist(), probability_calibrated=False))
    write_json(output / 'status.json', {'stage': 'network_training', 'test_evaluated': False})
    checkpoint = train(output / 'data/index.json', config, output / 'network')
    checkpoint_hash = file_sha256(checkpoint)
    write_json(output / 'models_frozen_before_test.json', dict(checkpoint_sha256=checkpoint_hash,
                 baseline_sha256=file_sha256(output / 'baseline_fitted_train_only.json'),
                 frozen_at_utc=datetime.now(timezone.utc).isoformat(), test_evaluated=False))
    write_json(output / 'status.json', {'stage': 'frozen_model_evaluation', 'test_evaluated': False})
    baseline_results, neural_results = {}, {}
    for split in ('validation', 'test'):
        rows, x = features[split]['rows'], features[split]['features']
        constant = np.full(len(rows), prevalence)
        linear_scores = linear.predict_proba(linear_scaler.transform(x))[:, 1]
        baseline_results[split] = dict(constant=assess(rows, constant, prevalence),
                                      logistic=assess(rows, linear_scores, prevalence))
        write_json(output / f'baseline_{split}_metrics.json', baseline_results[split])
        pd.DataFrame([{**{k: r[k] for k in ('subject_id', 'session_id', 'record_id', 'endpoint_sec', 'target', 'target_observed')},
                       'constant_score': float(c), 'logistic_score': float(p), 'probability_calibrated': False}
                      for r, c, p in zip(rows, constant, linear_scores)]).to_csv(output / f'baseline_{split}_scores.csv', index=False)
        neural_results[split] = predict(checkpoint, output / 'data/index.json', output / f'network_{split}', split=split, device='cuda')
        neural_frame = pd.read_csv(output / f'network_{split}/predictions.csv')
        expected = [(r['subject_id'], r['session_id'], r['record_id'], r['endpoint_sec']) for r in rows]
        actual = list(neural_frame[['subject_id', 'session_id', 'record_id', 'endpoint_sec']].itertuples(index=False, name=None))
        if actual != expected:
            raise ValueError('Baseline/network endpoint mismatch')
    history = json.loads((output / 'network/history.json').read_text())
    comparison = comparison_report(output, index, baseline_results, neural_results, history, time.perf_counter() - started)
    write_json(output / 'status.json', dict(stage='complete', test_evaluated=True,
                                          model_checkpoint_sha256=checkpoint_hash, total_seconds=time.perf_counter() - started))
    print('TEST_COMPARISON ' + json.dumps([r for r in comparison if r['split'] == 'test']), flush=True)
    return comparison


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', required=True)
    parser.add_argument('--config', required=True)
    parser.add_argument('--output-dir', required=True)
    args = parser.parse_args()
    run(args.root, args.config, args.output_dir)


if __name__ == '__main__':
    main()
