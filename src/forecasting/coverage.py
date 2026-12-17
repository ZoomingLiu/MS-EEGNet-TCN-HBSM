"""Count usable endpoints and distinct annotated onsets, without fitting a model.

Minimum warning lead is an audit/evaluation condition, not a label definition.
In particular, imminent seizures remain positive for the (t, t + H] target.
"""

from collections import defaultdict
import math


def coverage_report(index, minimum_warning_lead_seconds=0):
    horizon = index["protocol"]["horizon_minutes"] * 60
    lead = minimum_warning_lead_seconds
    if isinstance(lead, bool) or not isinstance(lead, (int, float)) or not math.isfinite(lead) or not 0 <= lead < horizon:
        raise ValueError("minimum_warning_lead_seconds must be finite and in [0, horizon)")
    count_fields = ("record_count", "input_endpoint_count", "observed_endpoint_count",
                    "positive_endpoint_count", "negative_endpoint_count", "censored_endpoint_count",
                    "catalog_event_count", "events_with_observed_positive_endpoint",
                    "events_with_minimum_lead_endpoint")
    groups, events_by_session = {}, defaultdict(list)
    for record in index["records"]:
        key = (record["split"], record["subject_id"])
        if key not in groups:
            groups[key] = {"split": key[0], "subject_id": key[1], "recorded_hours": 0.0,
                           **dict.fromkeys(count_fields, 0)}
        groups[key]["record_count"] += 1
        groups[key]["recorded_hours"] += (record["end_sec"] - record["start_sec"]) / 3600
    for event in index["events"]:
        identity = (event["subject_id"], event["session_id"])
        record = next(r for r in index["records"]
                      if (r["subject_id"], r["session_id"]) == identity
                      and r["start_sec"] <= event["onset_sec"] < r["end_sec"])
        key = (record["split"], event["subject_id"])
        groups[key]["catalog_event_count"] += 1
        events_by_session[(record["split"], *identity)].append(event["onset_sec"])
    positive_events, actionable_events = defaultdict(set), defaultdict(set)
    for row in index["rows"]:
        key = (row["split"], row["subject_id"])
        summary = groups[key]
        summary["input_endpoint_count"] += 1
        if not row["target_observed"]:
            summary["censored_endpoint_count"] += 1
            continue
        summary["observed_endpoint_count"] += 1
        summary["positive_endpoint_count" if row["target"] else "negative_endpoint_count"] += 1
        if row["target"]:
            for onset in events_by_session[(row["split"], row["subject_id"], row["session_id"])]:
                if row["endpoint_sec"] < onset <= row["forecast_end_sec"]:
                    event_key = (row["session_id"], onset)
                    positive_events[key].add(event_key)
                    if onset - row["endpoint_sec"] >= lead:
                        actionable_events[key].add(event_key)
    for key, summary in groups.items():
        summary["events_with_observed_positive_endpoint"] = len(positive_events[key])
        summary["events_with_minimum_lead_endpoint"] = len(actionable_events[key])
    summaries = [groups[key] for key in sorted(groups)]
    totals = {field: sum(row[field] for row in summaries) for field in ("recorded_hours", *count_fields)}
    subject_splits = defaultdict(set)
    for split, subject in groups:
        subject_splits[subject].add(split)
    return {"horizon_minutes": horizon / 60, "minimum_warning_lead_seconds": lead,
            "by_subject": summaries, "totals": totals,
            "subjects_in_multiple_splits": sorted(s for s, splits in subject_splits.items() if len(splits) > 1),
            "interpretation": (
                "Event counts are distinct annotated onsets with an evaluable prediction opportunity, not detected seizures. "
                "Overlapping endpoints are not independent samples. Minimum lead changes only this audit, not labels. "
                "Recorded hours include time without valid forecast endpoints and are not an alarm-rate denominator."
            )}
