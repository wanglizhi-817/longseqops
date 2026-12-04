from __future__ import annotations

from collections import defaultdict
from statistics import mean
from typing import Mapping, Sequence

from .bootstrap import clustered_mean_ci
from .io import number
from .metrics import brier, logloss, percentile
from .schema import validate_replays


def _frontier(variants: Sequence[Mapping[str, object]], excluded: Sequence[str] = ()) -> list[str]:
    variants = [row for row in variants if str(row["variant_id"]) not in set(excluded)]
    kept = []
    for candidate in variants:
        dominated = any(
            float(other["mean_logloss"]) <= float(candidate["mean_logloss"])
            and float(other["mean_cost_ms"]) <= float(candidate["mean_cost_ms"])
            and (
                float(other["mean_logloss"]) < float(candidate["mean_logloss"])
                or float(other["mean_cost_ms"]) < float(candidate["mean_cost_ms"])
            )
            for other in variants
        )
        if not dominated:
            kept.append(str(candidate["variant_id"]))
    return sorted(kept)


def _summarize(
    rows: Sequence[Mapping[str, object]], reference_rows: Mapping[str, Mapping[str, object]], bootstrap_iterations: int,
    cost_field: str,
) -> list[dict[str, object]]:
    grouped: dict[str, list[Mapping[str, object]]] = defaultdict(list)
    for row in rows:
        grouped[str(row.get("variant_id"))].append(row)
    output = []
    for variant, group in sorted(grouped.items()):
        losses = [logloss(number(row, "label"), number(row, "score")) for row in group]
        briers = [brier(number(row, "label"), number(row, "score")) for row in group]
        paired = []
        for row, loss in zip(group, losses):
            request_id = str(row.get("request_id"))
            if request_id in reference_rows:
                ref = reference_rows[request_id]
                paired.append((str(row.get("user_id")), loss - logloss(number(ref, "label"), number(ref, "score"))))
        ci = clustered_mean_ci(paired, iterations=bootstrap_iterations)
        cost_values = [number(row, cost_field) for row in group]
        record = {
            "variant_id": variant, "requests": len(group), "users": len({str(row.get("user_id")) for row in group}),
            "mean_logloss": mean(losses), "mean_brier": mean(briers),
            "loss_increase_vs_reference": ci,
            "mean_history_events": mean(number(row, "history_events") for row in group),
            "mean_history_bytes": mean(number(row, "history_bytes") for row in group),
            "mean_cost_ms": mean(cost_values), "p95_cost_ms": percentile(cost_values, 0.95),
            "cost_field": cost_field,
            "mean_state_age_ms": mean(number(row, "state_age_ms") for row in group),
        }
        record[f"mean_{cost_field}"] = record["mean_cost_ms"]
        record[f"p95_{cost_field}"] = record["p95_cost_ms"]
        output.append(record)
    return output


def analyze_replays(
    rows: Sequence[Mapping[str, object]], columns: Sequence[str], *, reference: str = "full",
    noop: str = "noop", bootstrap_iterations: int = 1000,
) -> dict[str, object]:
    if bootstrap_iterations <= 0:
        raise ValueError("bootstrap_iterations must be positive")
    validation = validate_replays(rows, columns, reference, noop)
    if not validation["valid"]:
        raise ValueError(f"invalid replay data: {validation['issues']}")
    reference_rows = {str(row.get("request_id")): row for row in rows if str(row.get("variant_id")) == reference}
    cost_field = str(validation["cost_field"])
    variants = _summarize(rows, reference_rows, bootstrap_iterations, cost_field)
    cohorts = []
    for cohort in sorted({str(row.get("cohort")) for row in rows}):
        subset = [row for row in rows if str(row.get("cohort")) == cohort]
        summary = _summarize(subset, reference_rows, bootstrap_iterations, cost_field)
        cohorts.append({
            "cohort": cohort,
            "requests": len({str(row.get("request_id")) for row in subset}),
            "users": len({str(row.get("user_id")) for row in subset}),
            "variants": summary,
            "frontier": _frontier(summary, (noop,)),
        })
    age_buckets = (("fresh_1m", 0, 60_000), ("1m_10m", 60_000, 600_000), ("10m_1h", 600_000, 3_600_000), ("stale_1h_plus", 3_600_000, float("inf")))
    staleness = []
    for name, low, high in age_buckets:
        group = [row for row in reference_rows.values() if low <= number(row, "state_age_ms") < high]
        if group:
            request_ids = {str(row.get("request_id")) for row in group}
            bucket_rows = [row for row in rows if str(row.get("request_id")) in request_ids]
            bucket_summary = _summarize(bucket_rows, reference_rows, bootstrap_iterations, cost_field)
            staleness.append({
                "bucket": name, "requests": len(group),
                "mean_logloss": mean(logloss(number(row, "label"), number(row, "score")) for row in group),
                "mean_state_age_ms": mean(number(row, "state_age_ms") for row in group),
                "variants": bucket_summary,
                "frontier": _frontier(bucket_summary, (noop,)),
            })
    return {
        "schema_version": "1.0", "reference_variant": reference, "noop_variant": noop,
        "validation": validation, "variants": variants, "frontier": _frontier(variants, (noop,)),
        "cohorts": cohorts, "state_staleness": staleness,
        "assumptions": {
            "frozen_model_replay": True, "cluster_bootstrap_unit": "user", "causal_claim": False,
            "warning": "Replay estimates model sensitivity under logged requests; online feedback and serving contention require shadow and randomized experiments.",
        },
    }
