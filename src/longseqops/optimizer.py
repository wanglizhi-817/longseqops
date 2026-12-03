from __future__ import annotations

import math
from typing import Mapping


def optimize_policy(
    analysis: Mapping[str, object], gpu_ms_budget: float, *, max_cohort_loss_increase: float = 0.01,
    cost_resolution_ms: float = 0.01,
) -> dict[str, object]:
    """Select one replayed policy per cohort under a traffic-weighted GPU budget."""
    if gpu_ms_budget < 0:
        raise ValueError("gpu_ms_budget must be non-negative")
    if cost_resolution_ms <= 0:
        raise ValueError("cost_resolution_ms must be positive")
    cohorts = list(analysis.get("cohorts", []))
    total_requests = sum(int(cohort["requests"]) for cohort in cohorts)
    if not cohorts or total_requests <= 0:
        raise ValueError("analysis has no cohort data")
    reference = str(analysis["reference_variant"])
    noop = str(analysis.get("noop_variant", "noop"))
    options = []
    rejected = []
    for cohort in cohorts:
        variants = {str(row["variant_id"]): row for row in cohort["variants"]}
        if reference not in variants:
            raise ValueError(f"cohort {cohort['cohort']} misses reference")
        baseline_loss = float(variants[reference]["mean_logloss"])
        allowed = []
        for variant in variants.values():
            if str(variant["variant_id"]) == noop:
                continue
            regression = float(variant["mean_logloss"]) - baseline_loss
            record = dict(variant)
            record["loss_increase_vs_full_mean"] = regression
            confidence_high = float(variant["loss_increase_vs_reference"]["high"])
            record["loss_increase_vs_full_ci_high"] = confidence_high
            if confidence_high <= max_cohort_loss_increase:
                allowed.append(record)
            else:
                rejected.append({
                    "cohort": cohort["cohort"], "variant_id": variant["variant_id"],
                    "reason": "cohort_quality_ci_high_gate", "loss_increase_mean": regression,
                    "loss_increase_ci_high": confidence_high,
                })
        options.append((cohort, allowed))
    if any(not variants for _, variants in options):
        return {
            "schema_version": "1.0", "feasible": False,
            "infeasible_reason": "no_quality_eligible_policy",
            "gpu_ms_budget": gpu_ms_budget,
            "max_cohort_loss_increase_ci_high": max_cohort_loss_increase,
            "minimum_feasible_gpu_ms": None, "rejected": rejected,
        }
    # DP key is discretized traffic-weighted average cost.
    budget_units = int(gpu_ms_budget / cost_resolution_ms + 1e-9)
    minimum_units = sum(
        min(math.ceil(
            (int(cohort["requests"]) / total_requests) * float(variant["mean_gpu_ms"])
            / cost_resolution_ms - 1e-12
        ) for variant in variants)
        for cohort, variants in options
    )
    states: dict[int, tuple[float, list[dict[str, object]]]] = {0: (0.0, [])}
    for cohort, variants in options:
        weight = int(cohort["requests"]) / total_requests
        next_states: dict[int, tuple[float, list[dict[str, object]]]] = {}
        for current_cost, (current_loss, selection) in states.items():
            for variant in variants:
                contribution_cost = weight * float(variant["mean_gpu_ms"])
                cost_units = current_cost + math.ceil(contribution_cost / cost_resolution_ms - 1e-12)
                if cost_units > budget_units:
                    continue
                contribution_loss = weight * float(variant["mean_logloss"])
                candidate = (current_loss + contribution_loss, selection + [{
                    "cohort": cohort["cohort"], "traffic_weight": weight,
                    "variant_id": variant["variant_id"], "mean_gpu_ms": variant["mean_gpu_ms"],
                    "mean_logloss": variant["mean_logloss"],
                    "loss_increase_vs_full_mean": variant["loss_increase_vs_full_mean"],
                    "loss_increase_vs_full_ci_high": variant["loss_increase_vs_full_ci_high"],
                }])
                if cost_units not in next_states or candidate[0] < next_states[cost_units][0]:
                    next_states[cost_units] = candidate
        # A state is useless when a cheaper state has equal or lower loss.
        states = {}
        best_loss = float("inf")
        for cost_units, value in sorted(next_states.items()):
            if value[0] < best_loss:
                states[cost_units] = value
                best_loss = value[0]
    if not states:
        return {
            "schema_version": "1.0", "feasible": False,
            "infeasible_reason": "gpu_budget_below_minimum",
            "gpu_ms_budget": gpu_ms_budget,
            "max_cohort_loss_increase_ci_high": max_cohort_loss_increase,
            "minimum_feasible_gpu_ms": minimum_units * cost_resolution_ms,
            "rejected": rejected,
        }
    cost, (objective, selection) = min(states.items(), key=lambda entry: (entry[1][0], entry[0]))
    actual_cost = sum(float(row["traffic_weight"]) * float(row["mean_gpu_ms"]) for row in selection)
    return {
        "schema_version": "1.0", "feasible": True, "gpu_ms_budget": gpu_ms_budget,
        "estimated_weighted_gpu_ms": actual_cost, "reserved_budget_units_ms": cost * cost_resolution_ms,
        "estimated_weighted_logloss": objective,
        "max_cohort_loss_increase_ci_high": max_cohort_loss_increase, "selection": selection, "rejected": rejected,
        "rollout_gates": ["frozen-replay", "state-parity", "shadow", "canary", "randomized-experiment"],
    }
