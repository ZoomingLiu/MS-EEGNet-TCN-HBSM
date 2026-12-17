"""Local temporal quality masks; immutable source and no zero-valued EEG imputation."""

import argparse
from collections import Counter, defaultdict
from copy import deepcopy
from pathlib import Path

import numpy as np

from .forecast_coverage_sensitivity import read, save, digest, record_grid, partition_feasibility, verify_reference


HISTORIES = (5, 10, 15)
POLICIES = ("strict", "mask95", "mask90", "mask80")


def good_blocks(record):
    count = (record["n_samples"] - record["phase"]) // 1280
    valid = np.ones(count, dtype=bool)
    valid[sorted(set(record["flat_blocks"] + record["oob_blocks"] + record["warm_blocks"]))] = False
    return valid


def mask_metrics(mask):
    mask = np.asarray(mask, dtype=bool)
    if mask.ndim != 1 or not len(mask) or len(mask) % 12:
        raise ValueError("Need complete minute positions")
    minutes = mask.reshape(-1, 12).mean(1)
    edges = np.flatnonzero(np.diff(np.r_[False, ~mask, False].astype(int))).reshape(-1, 2)
    gap = int(np.max(edges[:, 1]-edges[:, 0])) * 5 if len(edges) else 0
    center = float(np.mean((np.flatnonzero(mask)+.5)/len(mask))) if mask.any() else .5
    return dict(fraction=float(mask.mean()), min_minute=float(minutes.min()),
                last_minute=float(minutes[-1]), last_valid=bool(mask[-1]), max_gap_seconds=gap,
                time_center=center)


def accepted(metrics, minimum=.9):
    return (metrics["fraction"] + 1e-12 >= minimum and metrics["min_minute"] + 1e-12 >= 8/12
            and metrics["last_minute"] + 1e-12 >= 10/12 and metrics["last_valid"]
            and metrics["max_gap_seconds"] <= 15)


def add_masks(record, grid, history):
    valid = good_blocks(record)
    for name in POLICIES[1:]:
        grid["masks"][name] = np.zeros(len(grid["t"]), dtype=bool)
    for j in np.flatnonzero(grid["masks"]["time_only"]):
        a = int((grid["a"][j]-record["phase"])//1280)
        m = mask_metrics(valid[a:a+history*12])
        for name, minimum in (("mask95", .95), ("mask90", .9), ("mask80", .8)):
            grid["masks"][name][j] = accepted(m, minimum)
    return grid


def minute_summary_masked(logs, valid):
    logs, valid = np.asarray(logs), np.asarray(valid, dtype=bool)
    if logs.shape != (len(valid), 22, 7) or len(valid) % 12:
        raise ValueError("Expected [minute*12,22,7] with aligned mask")
    result = []
    for start in range(0, len(valid), 12):
        selected = valid[start:start+12]
        x = logs[start:start+12][selected].astype(float)
        if len(x) < 2 or not np.isfinite(x).all():
            raise ValueError("Insufficient finite observed blocks")
        t = (np.flatnonzero(selected)+.5)/12
        t -= t.mean()
        slope = np.einsum("tcf,t->cf", x, t)/np.dot(t, t)
        result.append(np.concatenate((x.mean(0).ravel(), x.std(0).ravel(), slope.ravel())))
    return np.asarray(result, dtype=np.float32)


def linear_features(logs, valid):
    x = np.median(logs[valid].astype(float), axis=1)
    if len(x) < 2 or not np.isfinite(x).all():
        raise ValueError("Missing observed EEG")
    t = (np.flatnonzero(valid)+.5)/12  # actual minutes, not compressed valid indices
    t -= t.mean()
    return np.r_[x.mean(0), np.einsum("tf,t->f", x, t)/np.dot(t, t)]


def make_plan(source):
    records, events, policy = (read(source/name) for name in ("records.json", "events.json", "policy.json"))
    groups = defaultdict(list)
    for ei, event in enumerate(events):
        groups[event["case"]].append((ei, event))
    decoded = {}
    for i, record in enumerate(records):
        if "phase" not in record:
            continue
        if (record["case"] not in policy["candidates"] or record["case"] in policy["excluded_cases"]
                or record["id"] in policy["previous_sealed_records"]
                or set(record["reasons"]) - {"no_clean_history"}):
            raise ValueError("Protected or excluded record")
        decoded[i] = record
    grids = {h: {i: add_masks(r, record_grid(r, groups[r["case"]], h, 15), h)
                 for i, r in decoded.items()} for h in HISTORIES}
    verification = verify_reference(records, grids[15], source)
    coverage = []
    for h in HISTORIES:
        for name in POLICIES:
            counts, ec = Counter(), Counter()
            for grid in grids[h].values():
                mask = grid["masks"][name]
                y = grid["target"][mask]
                counts.update(positive=int(np.sum(y==1)), negative=int(np.sum(y==0)), unknown=int(np.sum(y==-1)))
                ec.update(int(e) for e in grid["event"][mask] if e>=0)
            coverage.append(dict(history_minutes=h, horizon_minutes=15, policy=name, **dict(counts),
                                 events_ge10=sum(n>=10 for n in ec.values())))
    rows = []
    for i, grid in grids[15].items():
        common = np.logical_and.reduce([grids[h][i]["masks"]["mask90"] for h in HISTORIES])
        grid["masks"]["common"] = common
        for j in np.flatnonzero(common):
            ei = int(grid["event"][j])
            rows.append(dict(ri=i, t=float(grid["t"][j]), local=float(grid["t"][j]-records[i]["start"]),
                             target=int(grid["target"][j]), event=events[ei]["id"] if ei>=0 else None,
                             event_index=ei, strict15=bool(grid["masks"]["strict"][j])))
    # Reuse established record-matching semantics on copies only.
    from .forecast_clean import match
    recs, evs = deepcopy(records), deepcopy(events)
    by_rec = defaultdict(list)
    for i, row in enumerate(rows):
        by_rec[row["ri"]].append(i)
    case_splits = []
    for case in policy["candidates"]:
        local = {i:g for i,g in grids[15].items() if records[i]["case"]==case}
        split = partition_feasibility(records, local, "common", 10)
        case_splits.append(dict(case=case, **split))
        last = next((r["start"] for r in records if r["id"]==split.get("last_train_record")), None)
        for i, r in enumerate(recs):
            if r["case"]==case:
                r["split"] = ("train" if r["start"]<=last else "validation") if split["eligible"] and by_rec[i] else "coverage"
    pairs = match(recs, rows, evs, by_rec)
    ready = []
    for c in case_splits:
        c["matched_train"] = sum(p["case"]==c["case"] and p["split"]=="train" for p in pairs)
        c["matched_validation"] = sum(p["case"]==c["case"] and p["split"]=="validation" for p in pairs)
        c["ready"] = c["eligible"] and c["matched_train"]>=2 and c["matched_validation"]>=1
        if c["ready"]:
            ready.append(c["case"])
    for row in rows:
        row["case"] = recs[row["ri"]]["case"]
        row["split"] = recs[row["ri"]]["split"] if row["case"] in ready else "coverage"
    event_support = []
    for ei, e in enumerate(events):
        ri = next(i for i, r in enumerate(records) if r["id"] == e["record"])
        if ri not in decoded:
            continue
        g = grids[15][ri]
        hit = g["event"] == ei
        counts = {name: int(np.sum(hit & g["masks"][name]))
                  for name in ("time_only", *POLICIES, "common")}
        event_support.append(dict(event=e["id"], case=e["case"], record=e["record"],
                                  onset=e["onset"], onset_local=e["onset_local"], **counts))
    controls = []
    for c in case_splits:
        if not c["eligible"]:
            continue
        for split in ("train", "validation"):
            available = [dict(record=r["id"], negatives=sum(rows[j]["target"]==0 for j in by_rec[i]),
                              has_seizure=bool(r["events"]))
                         for i,r in enumerate(recs) if r["case"]==c["case"] and r["split"]==split]
            controls.append(dict(case=c["case"], split=split, records=available,
                                 no_seizure_records=sum(not r["has_seizure"] for r in available)))
    # Engineering checks only: fixed lexical record/earliest endpoint selection.
    # These rows never acquire train/validation status when the cohort is empty.
    recovered = {}
    for i, row in enumerate(rows):
        if row["target"]==1 and not row["strict15"]:
            recovered.setdefault(records[row["ri"]]["id"], i)
    smoke_ids = [recovered[rid] for rid in sorted(recovered)[:3]]
    return dict(coverage=coverage, cases=case_splits, ready_cases=ready, rows=rows,
                pairs=pairs, verification=verification, event_support=event_support,
                control_support=controls, smoke_row_ids=smoke_ids,
                common_counts={str(y):sum(r["target"]==y for r in rows) for y in (-1,0,1)}), records, events, policy


class MaskedDataset:
    def __init__(self, out):
        self.root = Path(out)
        self.plan = read(self.root/"plan.json")
        self.records = read(self.root/"source_records.json")
        self.cache = {}

    def get(self, row_id, history=15, inspection_only=False):
        if history not in HISTORIES:
            raise ValueError("Unsupported history")
        row = self.plan["rows"][row_id]
        rec = self.records[row["ri"]]
        if row["split"]=="coverage" and not (inspection_only and row_id in self.plan["smoke_row_ids"]):
            raise ValueError("Coverage-only row has no materialized features")
        if row["ri"] not in self.cache:
            with np.load(self.root/"blocks"/(rec["id"]+".npz"), allow_pickle=False) as f:
                self.cache = {row["ri"]: (f["logs"], f["valid"])}
        logs, valid = self.cache[row["ri"]]
        end = round((row["t"]-rec["start"])*256)
        b = (end-rec["phase"])//1280
        a = b-history*12
        x, mask = logs[a:b], valid[a:b]
        if len(mask)!=history*12 or not accepted(mask_metrics(mask)):
            raise ValueError("Row violates frozen mask policy")
        return x.copy(), mask.copy(), row["target"]


def materialize(source, data_root, out, plan, records, source_policy):
    from .forecast_clean import signal_blocks
    from .raw_audit import sha256
    if digest(Path(__file__).with_name("forecast_clean.py")) != source_policy["implementation_sha256"]:
        raise ValueError("Frozen feature builder changed")
    active = sorted({row["ri"] for row in plan["rows"] if row["split"]!="coverage"}
                    | {plan["rows"][i]["ri"] for i in plan["smoke_row_ids"]})
    audit = []
    (out/"blocks").mkdir()
    for k, ri in enumerate(active):
        rec = records[ri]
        print(f"MASK FEATURES {k+1}/{len(active)} {rec['id']}", flush=True)
        path = data_root/rec["source"]
        if sha256(path) != rec["sha256"]:
            raise ValueError("EDF changed")
        phase, logs, flat, rails, oob, warm = signal_blocks(path, rec)
        if phase!=rec["phase"]:
            raise ValueError("Phase changed")
        for got, key in ((flat.any(1), "flat_blocks"), (oob.any(1), "oob_blocks"), (warm, "warm_blocks")):
            np.testing.assert_array_equal(np.flatnonzero(got), rec[key])
        compared = 0
        if "features" in rec:
            if sha256(source/rec["features"]) != rec["features_sha256"]:
                raise ValueError("Old block cache changed")
            with np.load(source/rec["features"], allow_pickle=False) as old:
                np.testing.assert_array_equal(logs[old["block_ids"]], old["log_features"])
                compared = len(old["block_ids"])
        valid = ~(flat.any(1)|oob.any(1)|warm)
        logs[~valid] = np.nan
        np.savez_compressed(out/"blocks"/(rec["id"]+".npz"), logs=logs, valid=valid,
                            flat=flat.any(1), oob=oob.any(1), warm=warm, phase=np.int64(phase))
        audit.append(dict(record=rec["id"], source_sha256=rec["sha256"], flags_exact=True,
                          old_cache_blocks_exact=compared, valid_blocks=int(valid.sum())))
    ds = MaskedDataset(out)
    ids = [i for i, row in enumerate(plan["rows"]) if row["split"]!="coverage"]
    eeg = np.empty((len(ids),3,14)); quality = np.empty((len(ids),3,4))
    for n, i in enumerate(ids):
        for j, h in enumerate(HISTORIES):
            logs, valid, target = ds.get(i, h)
            minute = minute_summary_masked(logs, valid)
            if minute.shape!=(h,462) or not np.isfinite(minute).all():
                raise ValueError("Invalid masked minute statistics")
            eeg[n,j] = linear_features(logs,valid)
            q = mask_metrics(valid)
            quality[n,j] = [q["fraction"],q["last_minute"],q["max_gap_seconds"],q["time_center"]]
    np.savez_compressed(out/"diagnostic_features.npz", row_ids=np.asarray(ids,dtype=np.int64),
                        histories=np.asarray(HISTORIES), eeg=eeg, quality=quality)
    save(out/"feature_verification.json", dict(records=audit, materialized_rows=len(ids),
         feature_shape=list(eeg.shape), all_materialized_masks_checked=True,
         all_minute_statistics_finite=True, model_fitted=False))
    smoke_logs, smoke_masks, summaries, smoke = [], [], {}, []
    for i in plan["smoke_row_ids"]:
        row = plan["rows"][i]
        record = records[row["ri"]]["id"]
        for h in HISTORIES:
            logs, valid, target = ds.get(i, h, inspection_only=True)
            assert target==1 and not row["strict15"]
            if not np.isnan(logs[~valid]).all():
                raise ValueError("Masked samples must remain unavailable")
            minute = minute_summary_masked(logs, valid)
            perturbed = logs.copy(); perturbed[~valid] = 1e20
            np.testing.assert_array_equal(minute, minute_summary_masked(perturbed, valid))
            np.testing.assert_array_equal(linear_features(logs, valid), linear_features(perturbed, valid))
            if minute.shape!=(h,462) or not np.isfinite(minute).all():
                raise ValueError("Invalid smoke minute features")
            summaries[f"row_{i}_h{h}"] = minute
            smoke.append(dict(row_id=i, record=record, history=h, target=target,
                              mask=mask_metrics(valid), masked_value_invariance=True))
            if h==15:
                smoke_logs.append(logs); smoke_masks.append(valid)
    if smoke_logs:
        np.savez_compressed(out/"inspection_only.npz", row_ids=plan["smoke_row_ids"],
                            logs=np.stack(smoke_logs), valid=np.stack(smoke_masks), **summaries)
    save(out/"inspection_verification.json", dict(inspection_only=True, model_fitted=False,
                                                 rows=smoke, records_rebuilt=len(audit)))


def write_report(out, plan):
    lines = ["# 局部质量掩码：覆盖与数据准备", "",
             "主掩码为总有效比例 ≥90%，每分钟至少 8/12 块、末分钟至少 10/12 块、最后块有效、最长缺失不超过 15 秒。规则是工程对照，未认定临床有效。", "",
             "所有条件预测未来 15 分钟。下面按各条件自身可用端点统计；模型比较另外使用共同端点。", "",
             "| 历史分钟 | 策略 | 已知阳性 | 已知阴性 | 未知 | ≥10 唯一阳性端点的事件 |",
             "|---|---|---:|---:|---:|---:|"]
    for r in plan["coverage"]:
        lines.append(f"| {r['history_minutes']} | {r['policy']} | {r['positive']} | {r['negative']} | {r['unknown']} | {r['events_ge10']} |")
    lines.extend(["", "## 共同端点的分折和匹配", "",
                  "每个模型端点同时通过 5/10/15 分钟主掩码条件。原封存数据未读。配对是诊断控制，正式评分仍需保留全部已知时间轴。", "",
                  "| 病例 | 时间分折可行 | 匹配训练事件 | 匹配验证事件 | 是否达到开发实验门槛 |",
                  "|---|---|---:|---:|---|"])
    for c in plan["cases"]:
        lines.append(f"| {c['case']} | {c['eligible']} | {c['matched_train']} | {c['matched_validation']} | {c['ready']} |")
    lines.extend(["", "达到门槛的病例：" + (", ".join(plan["ready_cases"]) or "无") + "。", "",
                  "达到工程门槛不保证统计效力；新增事件来自可用性恢复，不代表发现生物标志物。", "",
                  "共同端点阳性/阴性/未知：" + str(plan["common_counts"]) + "。", "",
                  "已有严格 15/15 的 7,618 个端点及标签逐字段复现。特征重建和原缓存比较见 feature_verification.json；若该文件不存在则尚未完成特征交付。", "",
                  "MaskedDataset.get(row_id, history) 返回原位置 5 秒日志特征、显式 valid mask 和目标；不可见块为 NaN。minute_summary_masked 只统计有效块并保留原时间位置。", "",
                  "若未达到建模门槛，diagnostic_features.npz 是空数组；inspection_only.npz 仅供核验选定的恢复样本，不能作为训练或准确率证据。", ""])
    lines.extend(["## 各事件的 15 分钟输入覆盖", "",
                  "计数为未来 15 分钟内唯一归属于该事件、结局完整可观测的阳性端点。time_only 已排除历史不足和发作/发作后历史。", "",
                  "| 事件 | time_only | 严格 | mask90 | 5/10/15 共同 |", "|---|---:|---:|---:|---:|"])
    for e in plan["event_support"]:
        lines.append(f"| {e['event']} | {e['time_only']} | {e['strict']} | {e['mask90']} | {e['common']} |")
    lines.extend(["", "## 可行时间分折的阴性对照库存", "",
                  "本实验要求对照来自同划分内的无发作 EDF。某个发作 EDF 内有阴性端点，不代表有独立无发作对照文件。", ""])
    for c in plan["control_support"]:
        lines.append(f"- {c['case']} / {c['split']}：{len(c['records'])} 个有输入 EDF，其中 {c['no_seizure_records']} 个无发作 EDF。")
    lines.append("")
    (out/"README.md").write_text("\n".join(lines),encoding="utf-8")


def run(source, data_root, out):
    source, data_root, out = source.resolve(), data_root.resolve(), out.resolve()
    if out.exists() or out==source or source in out.parents or out==data_root or data_root in out.parents:
        raise ValueError("Use a separate new directory")
    names = ("records.json","events.json","policy.json","endpoints.npz")
    manifest = read(source/"manifest.json")
    frozen = {name:digest(source/name) for name in names}
    if any(manifest[name]!=value for name,value in frozen.items()):
        raise ValueError("Source manifest mismatch")
    plan, records, events, policy = make_plan(source)
    plan.update(source=str(source), source_sha256=frozen, implementation_sha256=digest(Path(__file__)),
                protocol_sha256=digest(Path(__file__).with_name("FORECAST_MASKED_PROTOCOL.md")),
                histories=list(HISTORIES), horizon_minutes=15, model_fitted=False)
    out.mkdir(parents=True)
    save(out/"plan.json",plan)
    save(out/"source_records.json",records)
    (out/"METHOD.md").write_bytes(Path(__file__).with_name("FORECAST_MASKED_PROTOCOL.md").read_bytes())
    print("READY CASES",plan["ready_cases"],flush=True)
    write_report(out,plan)
    materialize(source,data_root,out,plan,records,policy)
    if any(digest(source/name)!=value for name,value in frozen.items()):
        raise ValueError("Frozen source modified")
    save(out/"manifest.json",{p.relative_to(out).as_posix():digest(p) for p in sorted(out.rglob("*")) if p.is_file()})
    print("MASK DATA COMPLETE",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,required=True)
    parser.add_argument("--data-root",type=Path,required=True)
    parser.add_argument("--output-dir",type=Path,required=True)
    args=parser.parse_args()
    run(args.source,args.data_root,args.output_dir)
