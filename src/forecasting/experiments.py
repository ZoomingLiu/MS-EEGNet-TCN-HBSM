"""Prepare matched 15/30/60-minute horizon experiments and coverage reports.

This command inspects existing verified signals via mmap; it does not copy EEG,
fit a model, select a horizon based on test outcomes, or overwrite prior runs.
"""

import argparse
from dataclasses import replace
import json
from pathlib import Path

import pandas as pd
import yaml

from .config import load_config
from .coverage import coverage_report
from .prepare import build_index, file_sha256, read_events, read_records


def prepare_experiments(config, records_path, events_path, output_dir, horizons=(15, 30, 60),
                        minimum_warning_lead_seconds=0):
    out = Path(output_dir)
    if out.exists():
        raise FileExistsError("Use a new experiment directory; existing indices and configurations are never overwritten")
    horizons = tuple(horizons)
    if not horizons or len(set(horizons)) != len(horizons):
        raise ValueError("Supply a nonempty list of distinct horizon values")
    configs = [replace(config, horizon_minutes=h) for h in horizons]
    records = read_records(records_path, config)
    events = read_events(events_path, records)
    # Patient-independent comparisons must keep all sessions of a patient together.
    subject_splits = {}
    for record in records:
        subject = record["subject_id"]
        if subject in subject_splits and subject_splits[subject] != record["split"]:
            raise ValueError("Horizon comparison requires patient-disjoint splits; a subject appears in multiple splits")
        subject_splits[subject] = record["split"]
    provenance = {"records_csv_sha256": file_sha256(records_path), "events_csv_sha256": file_sha256(events_path)}
    prepared = []
    for cfg in configs:
        index = build_index(records, events, cfg)
        index["provenance"] = provenance
        index["coverage"] = coverage_report(index, minimum_warning_lead_seconds)
        prepared.append((cfg, index))
    # Retain the actual endpoint identities, not just equal sample counts.
    observed_maps = []
    for _, index in prepared:
        observed_maps.append({(r["split"], r["subject_id"], r["session_id"], r["endpoint_sec"]): r["target"]
                              for r in index["rows"] if r["target_observed"]})
    common_keys = set(observed_maps[0]).intersection(*(set(rows) for rows in observed_maps[1:]))
    key_columns = ["split", "subject_id", "session_id", "endpoint_sec"]
    target_columns = [f"target_h{h}" for h in horizons]
    common_rows = [{**dict(zip(key_columns, key)),
                    **{column: observed_maps[i][key] for i, column in enumerate(target_columns)}}
                   for key in sorted(common_keys)]
    coverage_rows = [{"horizon_minutes": cfg.horizon_minutes,
                      "minimum_warning_lead_seconds": minimum_warning_lead_seconds, **row}
                     for cfg, index in prepared for row in index["coverage"]["by_subject"]]
    warnings = []
    for cfg, index in prepared:
        for split in ("train", "validation", "test"):
            summaries = [r for r in index["coverage"]["by_subject"] if r["split"] == split]
            positives = sum(r["positive_endpoint_count"] for r in summaries)
            negatives = sum(r["negative_endpoint_count"] for r in summaries)
            if not positives or not negatives:
                warnings.append(f"H={cfg.horizon_minutes}, split={split}: positives={positives}, negatives={negatives}; "
                                "not enough class coverage for the planned train/evaluation comparison")
    if not common_keys:
        warnings.append("No common observed endpoints across all horizons; do not compare raw metrics as a matched-cohort result")
    summary = {"history_minutes": config.history_minutes, "endpoint_stride_seconds": config.endpoint_stride_seconds,
               "horizons_minutes": list(horizons), "minimum_warning_lead_seconds": minimum_warning_lead_seconds,
               "common_observed_endpoint_count": len(common_keys),
               "common_observed_by_split": {split: sum(key[0] == split for key in common_keys)
                                            for split in ("train", "validation", "test")},
               "subject_splits": subject_splits, "provenance": provenance, "warnings": warnings,
               "training_performed": False,
               "interpretation": "Choose the primary horizon before inspecting test performance. Labels differ by horizon; "
                                 "a common endpoint cohort does not make Accuracy/AP directly comparable. "
                                 "Audit minimum lead is measured from prediction endpoints; actual alarm persistence adds delay."}
    out.mkdir(parents=True, exist_ok=False)
    for cfg, index in prepared:
        run = out / f"horizon_{cfg.horizon_minutes}"
        run.mkdir()
        (run / "config.yaml").write_text(yaml.safe_dump(cfg.to_dict(), sort_keys=False), encoding="utf-8")
        (run / "index.json").write_text(json.dumps(index, ensure_ascii=False, allow_nan=False), encoding="utf-8")
        (run / "coverage.json").write_text(json.dumps(index["coverage"], indent=2, ensure_ascii=False), encoding="utf-8")
    pd.DataFrame(coverage_rows).to_csv(out / "coverage_by_subject.csv", index=False)
    pd.DataFrame(common_rows, columns=key_columns + target_columns).to_csv(out / "common_observed_endpoints.csv", index=False)
    (out / "experiment.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--records", required=True)
    parser.add_argument("--events", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--horizons", nargs="+", type=int, default=[15, 30, 60])
    parser.add_argument("--minimum-warning-lead-seconds", type=float, default=0,
                        help="Audit sufficiently early prediction opportunities; never changes labels or drops near-onset predictions")
    args = parser.parse_args(argv)
    result = prepare_experiments(load_config(args.config), args.records, args.events, args.output_dir,
                                 args.horizons, args.minimum_warning_lead_seconds)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
