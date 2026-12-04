from __future__ import annotations

import math
from collections import Counter, defaultdict
from typing import Mapping, Sequence

from .io import number


REQUIRED = {
    "request_id", "user_id", "cohort", "label", "variant_id", "score",
    "history_events", "history_bytes", "gpu_ms", "state_age_ms",
    "feature_timestamp_ms", "request_timestamp_ms",
}
BASE_REQUIRED = REQUIRED - {"gpu_ms"}


def validate_replays(
    rows: Sequence[Mapping[str, object]], columns: Sequence[str], reference: str = "full", noop: str = "noop",
    score_tolerance: float = 1e-12,
) -> dict[str, object]:
    issues: list[dict[str, object]] = []
    if reference == noop:
        return {"valid": False, "issues": [{"severity": "error", "code": "reference_equals_noop"}]}
    available = set(columns)
    missing = sorted(BASE_REQUIRED - available)
    cost_field = "device_ms" if "device_ms" in available else "gpu_ms" if "gpu_ms" in available else None
    if cost_field is None:
        missing.append("device_ms_or_gpu_ms")
    if missing:
        return {"valid": False, "issues": [{"severity": "error", "code": "missing_columns", "detail": missing}]}
    duplicates = Counter((str(row.get("request_id")), str(row.get("variant_id"))) for row in rows)
    duplicate_count = sum(count - 1 for count in duplicates.values() if count > 1)
    if duplicate_count:
        issues.append({"severity": "error", "code": "duplicate_request_variant", "count": duplicate_count})
    if not rows:
        return {"valid": False, "issues": [{"severity": "error", "code": "empty_replay_export"}]}
    grouped: dict[str, list[Mapping[str, object]]] = defaultdict(list)
    future_leak = negative_cost = invalid_probability = invalid_numeric = empty_identifier = 0
    numeric_fields = (
        "label", "score", "history_events", "history_bytes", str(cost_field), "state_age_ms",
        "feature_timestamp_ms", "request_timestamp_ms",
    )
    for row in rows:
        grouped[str(row.get("request_id"))].append(row)
        empty_identifier += any(not str(row.get(field, "")).strip() for field in ("request_id", "user_id", "cohort", "variant_id"))
        try:
            invalid_numeric += any(not math.isfinite(float(row.get(field))) for field in numeric_fields)
        except (TypeError, ValueError):
            invalid_numeric += 1
        future_leak += number(row, "feature_timestamp_ms") > number(row, "request_timestamp_ms")
        negative_cost += any(number(row, field) < 0 for field in ("history_events", "history_bytes", str(cost_field), "state_age_ms"))
        invalid_probability += not (0 <= number(row, "label") <= 1 and 0 < number(row, "score") < 1)
    if future_leak:
        issues.append({"severity": "error", "code": "future_feature_leakage", "count": future_leak})
    if negative_cost:
        issues.append({"severity": "error", "code": "negative_cost_or_age", "count": negative_cost})
    if invalid_probability:
        issues.append({"severity": "error", "code": "invalid_label_or_probability", "count": invalid_probability})
    if invalid_numeric:
        issues.append({"severity": "error", "code": "invalid_or_nonfinite_numeric", "count": invalid_numeric})
    if empty_identifier:
        issues.append({"severity": "error", "code": "empty_identifier", "count": empty_identifier})
    missing_reference = missing_noop = inconsistent_request = noop_mismatch = noop_contract_mismatch = 0
    variant_sets = Counter()
    for group in grouped.values():
        by_variant = {str(row.get("variant_id")): row for row in group}
        variant_sets[tuple(sorted(by_variant))] += 1
        if reference not in by_variant:
            missing_reference += 1
            continue
        if noop not in by_variant:
            missing_noop += 1
        identities = {
            (str(row.get("user_id")), str(row.get("cohort")), number(row, "label"), number(row, "request_timestamp_ms"))
            for row in group
        }
        if len(identities) != 1:
            inconsistent_request += 1
        if noop in by_variant and abs(number(by_variant[noop], "score") - number(by_variant[reference], "score")) > score_tolerance:
            noop_mismatch += 1
        if noop in by_variant and any(
            number(by_variant[noop], field) != number(by_variant[reference], field)
            for field in ("history_events", "history_bytes", "feature_timestamp_ms", "state_age_ms")
        ):
            noop_contract_mismatch += 1
    if missing_reference:
        issues.append({"severity": "error", "code": "missing_reference", "count": missing_reference})
    if missing_noop:
        issues.append({"severity": "error", "code": "missing_noop", "count": missing_noop})
    if inconsistent_request:
        issues.append({"severity": "error", "code": "inconsistent_request_identity", "count": inconsistent_request})
    if noop_mismatch:
        issues.append({"severity": "error", "code": "noop_score_mismatch", "count": noop_mismatch})
    if noop_contract_mismatch:
        issues.append({"severity": "error", "code": "noop_history_contract_mismatch", "count": noop_contract_mismatch})
    if len(variant_sets) > 1:
        issues.append({"severity": "error", "code": "nonuniform_variant_coverage", "patterns": len(variant_sets)})
    return {
        "schema_version": "1.0",
        "valid": not any(issue["severity"] == "error" for issue in issues),
        "rows": len(rows), "requests": len(grouped),
        "users": len({str(row.get("user_id")) for row in rows}),
        "variants": sorted({str(row.get("variant_id")) for row in rows}),
        "cost_field": cost_field,
        "issues": issues,
    }
