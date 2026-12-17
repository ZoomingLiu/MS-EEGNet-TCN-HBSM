"""Metadata-only coverage decomposition; does not change the curated dataset."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path

import numpy as np


FS, BLOCK, STRIDE = 256, 1280, 30
STAGES = ("time_only", "flat_only", "flat_oob", "strict")
SETTINGS = ((15, 15), (15, 10), (10, 15), (10, 10))
THRESHOLDS = (1, 5, 10)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def record_grid(record, indexed_events, history, horizon):
    """Derive endpoints independently from annotations and cached block flags.

    Only input quality affects eligibility. Labels use physical EDF coverage,
    including the existing conservative unknown-at-exact-file-end convention.
    """
    start, end = record["start"], record["end"]
    t = np.arange((np.floor(start / STRIDE) + 1) * STRIDE, end + 1e-8, STRIDE)
    left = t - history * 60
    a = np.rint((left - start) * FS).astype(np.int64)
    b = np.rint((t - start) * FS).astype(np.int64)
    valid = a >= 2 * FS
    hits = np.zeros(len(t), dtype=np.int64)
    event_id = np.full(len(t), -1, dtype=np.int64)
    for ei, event in indexed_events:
        if event["onset"] is None or event["offset"] is None:
            raise ValueError("Unlocated event in a decoded case")
        valid &= ~((event["onset"] <= t) & (left < event["offset"] + 3600))
        if event["record"] == record["id"]:
            hit = (t < event["onset"]) & (event["onset"] <= t + horizon * 60)
            hits += hit
            event_id[hit] = ei
    known = t + horizon * 60 < end
    target = np.where(known, hits > 0, -1).astype(np.int8)
    event_id = np.where(known & (hits == 1), event_id, -1)
    count = (record["n_samples"] - record["phase"]) // BLOCK
    lo = (a - record["phase"]) // BLOCK
    hi = (b - record["phase"]) // BLOCK
    if np.any(valid & (((a - record["phase"]) % BLOCK != 0) | (lo < 0) | (hi > count))):
        raise ValueError("History does not align with audited blocks")
    masks = {"time_only": valid.copy()}
    for stage, key in zip(STAGES[1:], ("flat_blocks", "oob_blocks", "warm_blocks")):
        flags = np.zeros(count, dtype=np.int64)
        ids = np.asarray(record[key], dtype=int)
        if np.any((ids < 0) | (ids >= count)):
            raise ValueError("Block flag outside record")
        flags[ids] = 1
        prefix = np.r_[0, np.cumsum(flags)]
        bad = prefix[np.clip(hi, 0, count)] != prefix[np.clip(lo, 0, count)]
        valid &= ~bad
        masks[stage] = valid.copy()
    return dict(t=t, a=a, b=b, target=target, event=event_id,
                multiple=(hits > 1) & known, masks=masks)


def partition_feasibility(records, grids, stage, threshold):
    """Count earliest eligible EDF prefixes, without assigning dataset splits."""
    active = [i for i in grids if grids[i]["masks"][stage].any()]
    active.sort(key=lambda i: (records[i]["start"], records[i]["id"]))

    def count(ids):
        events, negatives = Counter(), 0
        for i in ids:
            grid = grids[i]
            mask = grid["masks"][stage]
            events.update(int(e) for e in grid["event"][mask] if e >= 0)
            negatives += int(np.sum(grid["target"][mask] == 0))
        return sum(n >= threshold for n in events.values()), negatives

    for cut in range(1, len(active) + 1):
        train_events, train_negatives = count(active[:cut])
        if train_events < 2 or train_negatives < 20:
            continue
        val_events, val_negatives = count(active[cut:])
        return dict(eligible=val_events >= 1 and val_negatives >= 20,
                    train_events=train_events, validation_events=val_events,
                    train_negatives=train_negatives, validation_negatives=val_negatives,
                    last_train_record=records[active[cut - 1]]["id"],
                    first_validation_record=records[active[cut]]["id"] if cut < len(active) else None)
    return dict(eligible=False, reason="no_training_prefix_with_two_events_and_twenty_negatives")


def verify_reference(records, grids, source):
    fields = {k: [] for k in ("record", "endpoint_sec", "start_sample", "end_sample", "target", "event", "multiple_events")}
    for i in sorted(grids):
        grid = grids[i]
        mask = grid["masks"]["strict"]
        fields["record"].append(np.full(int(mask.sum()), i))
        for key, src in (("endpoint_sec", "t"), ("start_sample", "a"), ("end_sample", "b"),
                         ("target", "target"), ("event", "event"), ("multiple_events", "multiple")):
            fields[key].append(grid[src][mask])
    with np.load(source / "endpoints.npz", allow_pickle=False) as reference:
        for key, values in fields.items():
            np.testing.assert_array_equal(np.concatenate(values), reference[key], err_msg=key)
        total = len(reference["target"])
    return dict(passed=True, endpoints_compared=total, fields_compared=list(fields))


def analyze(records, events, policy, source):
    grouped = defaultdict(list)
    for i, event in enumerate(events):
        grouped[event["case"]].append((i, event))
    decoded = {}
    for i, record in enumerate(records):
        if "phase" not in record:
            continue
        if (record["case"] not in policy["candidates"] or record["case"] in policy["excluded_cases"]
                or record["id"] in policy["previous_sealed_records"]
                or set(record["reasons"]) - {"no_clean_history"}):
            raise ValueError("Unexpected protected or excluded decoded record")
        decoded[i] = record
    scenarios = []
    verification = {}
    for history, horizon in SETTINGS:
        grids = {i: record_grid(r, grouped[r["case"]], history, horizon) for i, r in decoded.items()}
        if (history, horizon) == (15, 15):
            verification = verify_reference(records, grids, source)
        for stage in STAGES:
            counts = Counter()
            event_counts = Counter()
            cases = []
            for case in policy["candidates"]:
                local = {i: g for i, g in grids.items() if records[i]["case"] == case}
                cc, ec = Counter(), Counter()
                for grid in local.values():
                    mask = grid["masks"][stage]
                    y = grid["target"][mask]
                    cc.update(records_with_inputs=int(mask.any()), positive=int(np.sum(y == 1)),
                              negative=int(np.sum(y == 0)), unknown=int(np.sum(y == -1)),
                              multiple_event_positive=int(np.sum(grid["multiple"][mask])))
                    ec.update(int(e) for e in grid["event"][mask] if e >= 0)
                case_row = dict(case=case, decoded_records=len(local),
                                **{k: cc[k] for k in ("records_with_inputs", "positive", "negative", "unknown", "multiple_event_positive")},
                                events_ge={str(n): sum(v >= n for v in ec.values()) for n in THRESHOLDS},
                                chronological={str(n): partition_feasibility(records, local, stage, n) for n in THRESHOLDS})
                cases.append(case_row)
                counts.update(cc)
                event_counts.update(ec)
            summary = dict(decoded_records=len(decoded), **dict(counts),
                           known=counts["positive"] + counts["negative"],
                           events_ge={str(n): sum(v >= n for v in event_counts.values()) for n in THRESHOLDS},
                           chronological_cases={str(n): [c["case"] for c in cases if c["chronological"][str(n)]["eligible"]]
                                                for n in THRESHOLDS})
            event_rows = [dict(id=e["id"], case=e["case"], record=e["record"],
                               positive_unique=event_counts[i], source_reasons=e.get("record_reasons", []))
                          for i, e in enumerate(events)]
            scenarios.append(dict(history_minutes=history, horizon_minutes=horizon, stage=stage,
                                  summary=summary, cases=cases, events=event_rows))
    # Reproduce the existing three-stage event attrition, not just the final total.
    old = {r["case"]: r for r in read(source / "attrition.json")}
    for scenario in scenarios:
        if (scenario["history_minutes"], scenario["horizon_minutes"]) != (15, 15):
            continue
        old_stage = {"time_only": "time_only", "flat_only": "after_flat", "strict": "after_all"}.get(scenario["stage"])
        if old_stage is None:
            continue
        for case in scenario["cases"]:
            expected = old[case["case"]].get(old_stage + "_events_ge10", 0)
            if case["events_ge"]["10"] != expected:
                raise ValueError("Existing event attrition did not reproduce")
    verification["existing_event_attrition_reproduced"] = True
    return scenarios, verification


def write_report(out, scenarios, verification):
    title = {"time_only": "仅时间条件", "flat_only": "+ 平直块排除",
             "flat_oob": "+ 数字越界排除", "strict": "+ 重置热身（严格）"}
    lines = ["# 连续预警覆盖敏感性分析", "", "这是元数据覆盖审计，不是训练结果。方案见 STUDY_PROTOCOL.md。", "",
             "- 固定现有候选与病例/记录排除，分析包含原来因无干净 15 分钟历史而未产出样本、但已完成信号审计的 EDF。",
             "- 未读新 EEG，未打开封存信号，未修改原数据包；忽略质量标记的条件不代表这些信号可用于训练。",
             "- 每次发作前的重叠端点不独立；≥10 是覆盖门槛。时间分折可行不等于已匹配对照或正式队列已准备好。",
             "- 未知未来保留为 unknown；本表不估算报警暴露时长或准确率。", "",
             "| 历史/未来（分钟） | 筛选阶段 | 已知端点 | 阳性端点 | 未知端点 | ≥1 / ≥5 / ≥10 端点事件 | 时间分折可行病例（≥10） |",
             "|---|---|---:|---:|---:|---|---|"]
    for row in scenarios:
        s = row["summary"]
        numbers = " / ".join(str(s["events_ge"][str(n)]) for n in THRESHOLDS)
        names = ", ".join(s["chronological_cases"]["10"]) or "无"
        lines.append(f"| {row['history_minutes']}/{row['horizon_minutes']} | {title[row['stage']]} | {s['known']} | {s['positive']} | {s['unknown']} | {numbers} | {names} |")
    index = {(r["history_minutes"], r["horizon_minutes"], r["stage"]): r["summary"] for r in scenarios}
    base, flat, oob = (index[15, 15, k] for k in ("strict", "flat_only", "flat_oob"))
    shorter = index[10, 10, "strict"]
    lines.extend(["", "## 本轮发现与下一步", "",
                  f"15/15 设置中，平直筛选后有 {flat['events_ge']['10']} 次事件达到 ≥10 端点门槛；加入数字越界块排除后剩 {oob['events_ge']['10']} 次；加入滤波重置热身后仍为 {base['events_ge']['10']} 次。",
                  f"重置热身使已知端点从 {oob['known']} 降至 {base['known']}，阳性端点从 {oob['positive']} 降至 {base['positive']}。在此固定筛选顺序下，主要覆盖损失出现在数字越界块排除环节，而非两秒热身本身。",
                  f"严格 10/10 有 {shorter['events_ge']['10']} 次达门槛事件；时间分折初步可行病例为 {', '.join(shorter['chronological_cases']['10']) or '无'}。这不证明 10/10 预测更好；匹配对照、特征提取及性能验证尚未完成。",
                  "下一步优先抽查数字越界导致的被排除片段及其物理标定，量化单个坏块对长历史的扩散影响；同时核对缺失 EDF 和标注分歧。任何质量规则变更先记录理由，再重建特征，不能为了得到更好分数选择规则。", "",
                  "## 解释边界", "",
                  "不同时间条件会改变阳性比例、覆盖事件以及可行分折。不能由端点或事件增加推断生物标志物更多、预测更准，也不能据此直接选成绩最佳的任务。",
                  "三个非严格阶段用于按顺序分解筛选损失；它们不是已重新计算滤波状态的候选预处理方案。严格 10 分钟条件的新增输入也尚未提取特征。",
                  "该队列受到历史封存、固定通道、缺失文件和病例隔离等条件限制，不代表整个 CHB-MIT 的最大可用性。没有覆盖不等于没有可学习信号。",
                  "最低可行性规则中的两个训练事件和一个验证事件仅是工程门槛，不能保证统计效力。匹配对照仍需另外验证。", "",
                  "## 复核", "",
                  f"strict 15/15 的 {verification['endpoints_compared']} 个端点、标签、采样位置与事件归属与原索引逐项一致，原三阶段逐病例事件筛选计数一致。",
                  "输入哈希在读取前对照原 manifest.json，分析后复核未变。完整逐病例和逐事件结果见 coverage.json；新文件校验见 manifest.json。",
                  "没有重新核对全部原始 EDF；本轮复用已经完成的信号审计。", ""])
    (out / "README.md").write_text("\n".join(lines), encoding="utf-8")


def run(source, out):
    source, out = source.resolve(), out.resolve()
    if out == source or source in out.parents:
        raise ValueError("Output must be separate from the frozen source package")
    if out.exists():
        raise FileExistsError("Use a new output directory")
    names = ("records.json", "events.json", "policy.json", "attrition.json", "endpoints.npz", "verification.json")
    source_manifest = read(source / "manifest.json")
    frozen = {name: digest(source / name) for name in names}
    if any(frozen[name] != source_manifest[name] for name in names):
        raise ValueError("Source package does not match its manifest")
    manifest_digest = digest(source / "manifest.json")
    records, events, policy = (read(source / name) for name in names[:3])
    expected = dict(sample_rate=256, endpoint_stride_seconds=30, window_seconds=5,
                    postictal_seconds=3600, filter_warmup_seconds=2.0,
                    history_minutes=15, horizon_minutes=15)
    if any(policy["protocol"].get(k) != v for k, v in expected.items()):
        raise ValueError("Source protocol differs from the audited reference")
    scenarios, verification = analyze(records, events, policy, source)
    if any(digest(source / name) != value for name, value in frozen.items()) or digest(source / "manifest.json") != manifest_digest:
        raise ValueError("Source changed during analysis")
    out.mkdir(parents=True)
    protocol = Path(__file__).with_name("FORECAST_RELIABILITY_STUDY.md")
    (out / "STUDY_PROTOCOL.md").write_bytes(protocol.read_bytes())
    result = dict(purpose="metadata coverage only; not performance evaluation", source=str(source),
                  source_sha256=frozen, source_manifest_sha256=manifest_digest,
                  implementation_sha256=digest(Path(__file__)), protocol_sha256=digest(protocol),
                  model_fitted=False, raw_eeg_read=False, formal_splits_assigned=False,
                  matched_controls_checked=False, verification=verification, scenarios=scenarios)
    save(out / "coverage.json", result)
    write_report(out, scenarios, verification)
    save(out / "manifest.json", {p.name: digest(p) for p in sorted(out.iterdir()) if p.is_file()})
    for row in scenarios:
        print(row["history_minutes"], row["horizon_minutes"], row["stage"], json.dumps(row["summary"], ensure_ascii=False))
    print("Verified:", json.dumps(verification))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    run(args.source, args.output_dir)
