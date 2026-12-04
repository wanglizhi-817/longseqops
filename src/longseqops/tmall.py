from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Mapping, Sequence

from .schema import validate_replays


TRAIN_REQUIRED = {"user_id", "merchant_id", "label"}
PREDICTION_REQUIRED = {
    "user_id", "merchant_id", "variant_id", "score", "history_events", "history_bytes", "gpu_ms",
    "state_age_ms", "feature_timestamp_ms", "request_timestamp_ms", "model_version", "policy_version",
    "hardware_profile",
}


def _read(path: str | Path) -> tuple[list[dict[str, str]], list[str]]:
    with Path(path).open("r", encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        return list(reader), list(reader.fieldnames or [])


def _finite(row: Mapping[str, object], field: str) -> float:
    try:
        value = float(row.get(field, ""))
    except (TypeError, ValueError) as error:
        raise ValueError(f"{field} must be numeric") from error
    if not math.isfinite(value):
        raise ValueError(f"{field} must be finite")
    return value


def _cohort(events: int) -> str:
    if events < 50:
        return "history_000_049"
    if events < 200:
        return "history_050_199"
    if events < 1000:
        return "history_200_999"
    return "history_1000_plus"


def _declared_variants(path: str | Path | None) -> set[str] | None:
    if path is None:
        return None
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    variants = payload.get("variants")
    if not isinstance(variants, dict) or not variants:
        raise ValueError("policy registry must contain a non-empty variants object")
    return {str(name) for name in variants}


def import_tmall_replays(
    train_path: str | Path,
    predictions_path: str | Path,
    output_path: str | Path,
    *,
    registry_path: str | Path | None = None,
    reference: str = "full",
    noop: str = "noop",
) -> dict[str, object]:
    """Join official Tmall repeat-buyer labels with externally profiled frozen-policy predictions.

    The importer deliberately does not train a benchmark model or invent serving cost. A model
    harness must export scores and measurements for every declared policy on identical pairs.
    """
    train, train_columns = _read(train_path)
    missing_train = sorted(TRAIN_REQUIRED - set(train_columns))
    if missing_train:
        raise ValueError(f"Tmall train file misses columns: {missing_train}")
    labels: dict[tuple[str, str], float] = {}
    for row in train:
        pair = (str(row.get("user_id", "")).strip(), str(row.get("merchant_id", "")).strip())
        label = _finite(row, "label")
        if not all(pair) or label not in {0.0, 1.0}:
            raise ValueError("Tmall train pairs require non-empty IDs and binary labels")
        if pair in labels:
            raise ValueError(f"duplicate Tmall train pair: {pair}")
        labels[pair] = label

    predictions, prediction_columns = _read(predictions_path)
    missing_predictions = sorted(PREDICTION_REQUIRED - set(prediction_columns))
    if missing_predictions:
        raise ValueError(f"profiled predictions miss columns: {missing_predictions}")
    if not predictions:
        raise ValueError("profiled predictions are empty")
    groups: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for row in predictions:
        pair = (str(row.get("user_id", "")).strip(), str(row.get("merchant_id", "")).strip())
        if pair not in labels:
            raise ValueError(f"prediction pair is absent from official train labels: {pair}")
        if any(not str(row.get(field, "")).strip() for field in ("variant_id", "model_version", "policy_version", "hardware_profile")):
            raise ValueError("variant and provenance fields cannot be empty")
        for field in ("score", "history_events", "history_bytes", "gpu_ms", "state_age_ms", "feature_timestamp_ms", "request_timestamp_ms"):
            _finite(row, field)
        if not 0 < _finite(row, "score") < 1:
            raise ValueError("score must be a probability in (0, 1)")
        if any(_finite(row, field) < 0 for field in ("history_events", "history_bytes", "gpu_ms", "state_age_ms")):
            raise ValueError("history and measured profile values must be non-negative")
        if any(_finite(row, field) != int(_finite(row, field)) for field in ("history_events", "history_bytes")):
            raise ValueError("history_events and history_bytes must be integers")
        groups[pair].append(row)

    declared = _declared_variants(registry_path)
    output: list[dict[str, object]] = []
    provenance: set[tuple[str, str, str]] = set()
    for pair, rows in sorted(groups.items()):
        by_variant = {str(row["variant_id"]): row for row in rows}
        if len(by_variant) != len(rows):
            raise ValueError(f"duplicate variant for Tmall pair: {pair}")
        observed = set(by_variant)
        if declared is not None and observed != declared:
            raise ValueError(f"pair {pair} variants differ from registry: observed={sorted(observed)}")
        if reference not in by_variant or noop not in by_variant:
            raise ValueError(f"pair {pair} must contain {reference} and {noop}")
        full_events = int(_finite(by_variant[reference], "history_events"))
        cohort = _cohort(full_events)
        request_id = f"tmall:{pair[0]}:{pair[1]}"
        for variant, row in sorted(by_variant.items()):
            provenance.add((row["model_version"], row["policy_version"], row["hardware_profile"]))
            output.append({
                "request_id": request_id,
                "user_id": pair[0],
                "merchant_id": pair[1],
                "cohort": cohort,
                "label": labels[pair],
                "variant_id": variant,
                "score": row["score"],
                "history_events": row["history_events"],
                "history_bytes": row["history_bytes"],
                "gpu_ms": row["gpu_ms"],
                "state_age_ms": row["state_age_ms"],
                "feature_timestamp_ms": row["feature_timestamp_ms"],
                "request_timestamp_ms": row["request_timestamp_ms"],
                "dataset": "Tianchi Tmall Repeat Buyer Prediction",
                "model_version": row["model_version"],
                "policy_version": row["policy_version"],
                "hardware_profile": row["hardware_profile"],
            })

    if len(provenance) != 1:
        raise ValueError("one import cannot mix model, policy-registry, or hardware-profile versions")

    columns = list(output[0])
    validation = validate_replays(output, columns, reference, noop)
    if not validation["valid"]:
        raise ValueError(f"imported Tmall replay is invalid: {validation['issues']}")
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(output)
    return {
        "schema_version": "1.0",
        "dataset": "Tianchi Tmall Repeat Buyer Prediction",
        "capability_scope": "label join and replay/profile qualification; model training and policy replay are external",
        "requests": len(groups),
        "rows": len(output),
        "variants": sorted({row["variant_id"] for row in output}),
        "provenance_profiles": len(provenance),
        "output": str(target),
        "validation": validation,
    }
