# Production playbook

## Gate 0 — define the decision

Write the exact question before replay: for example, “Can casual users use `last_100` while power buyers keep `full`, with ≤0.002 cohort logloss regression and ≤4.5 ms traffic-weighted GPU time?” Do not run every possible ablation and choose a story afterward.

## Gate 1 — harness qualification

The `noop` variant must reproduce, per request:

- score within the declared numerical tolerance;
- history event count and bytes;
- feature timestamp and cached-state age.

Any failure invalidates the replay. Aggregate similarity is insufficient.

## Gate 2 — frozen-model evidence

Lock model weights, requests, outcomes, hardware profile and batch regime. Change only the history policy. Review:

- paired mean loss and user-cluster confidence interval;
- cohort worst case, not only overall average;
- history bytes, mean/p95 GPU ms and state age;
- frontier membership and sensitivity to the quality gate.

## Gate 3 — offline/online state parity

Shadow the selected policies against live state construction. Compare event count, event-type mix, latest timestamp, serialized bytes and model scores. A good offline policy with a stale or divergent state builder is not deployable.

## Gate 4 — canary

Start with 0.1–1% traffic. Required guardrails:

- p50/p95/p99 latency and timeout;
- feature-store QPS/bytes, cache hit and state age;
- GPU utilization, memory, batch occupancy and queueing;
- empty/fallback rate;
- primary ranking and business metrics by cohort;
- negative feedback, diversity and long-term experience metrics.

Pretest rollback to the reference history policy.

## Gate 5 — randomized experiment

Power the experiment for the primary business metric. Pre-register the metric, MDE, duration, cohort guardrails and stopping rule. Replay evidence selects candidates; it does not establish causal lift.

## Operations

Every policy plan should reference replay data dates, code commit, model version, state builder, hardware/profile, variant registry and confidence configuration. Re-run when traffic mix, model, hardware or feature storage changes.
