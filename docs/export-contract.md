# Frozen replay export contract

For the production path, LongSeqOps does not access a company model or raw user sequence directly. The owning model platform produces a matched replay table inside the approved data boundary. The separate public benchmark reads only declared public datasets and never qualifies a production release.

## Experimental unit

One row is one `(request_id, variant_id)`. Every request must have:

- exactly one `full` reference;
- exactly one `noop` replay that consumes the same history state and reproduces the reference score;
- every declared history policy evaluated with the same frozen model and label. If a policy cannot apply, emit its registered fallback result rather than silently dropping the row.

All variants for a request must share `user_id`, `cohort`, `label` and `request_timestamp_ms`.

## Required columns

| Column | Meaning | Collection rule |
|---|---|---|
| `request_id` | Stable replay key | Sample requests first; retain every variant |
| `user_id` | Bootstrap cluster key | Tokenize before export |
| `cohort` | Predeclared policy segment | Must be known before outcome |
| `label` | Mature binary/soft outcome | Same window across variants |
| `variant_id` | History policy | Immutable registry name |
| `score` | Frozen-model probability | Calibrated to `(0,1)` |
| `history_events` | Events actually consumed | Measure after filtering/retrieval |
| `history_bytes` | Bytes read/transferred | Measure at the model boundary |
| `gpu_ms` | Target-hardware inference time | Profile the same batch regime |
| `state_age_ms` | Age of cached user state | At request time |
| `feature_timestamp_ms` | Latest event/feature time | Must not exceed request time |
| `request_timestamp_ms` | Event-time request clock | Never replay processing time |

## Variant registry

Keep the registry outside ad-hoc notebook code. A policy should declare:

- maximum event count and age;
- included/excluded event types;
- deduplication and negative-feedback rules;
- compression/retrieval model version;
- tie-breaking and fallback behavior;
- expected feature-store and serving versions.

LongSeqOps only selects among variants that were actually replayed. It does not interpolate an unmeasured length.

## SQL-shaped export pattern

```sql
SELECT
  r.request_id,
  hash_user(r.user_id) AS user_id,
  r.predeclared_cohort AS cohort,
  l.mature_label AS label,
  p.variant_id,
  p.frozen_model_probability AS score,
  p.consumed_event_count AS history_events,
  p.bytes_at_model_boundary AS history_bytes,
  p.profiled_gpu_ms AS gpu_ms,
  r.request_ts_ms - p.user_state_built_ts_ms AS state_age_ms,
  p.latest_feature_ts_ms AS feature_timestamp_ms,
  r.request_ts_ms AS request_timestamp_ms
FROM sampled_requests r
JOIN mature_labels l USING (request_id)
JOIN frozen_policy_replays p USING (request_id)
WHERE r.request_date BETWEEN :start AND :end;
```

This is a contract template, not executable vendor SQL. Compute `gpu_ms` from the target serving profiler; do not derive it from `history_events²`.

The public benchmark uses `device_ms` instead because it may run on CPU. The analyzer accepts either `gpu_ms` or `device_ms`, records which field qualified the analysis, and never relabels CPU wall-clock as GPU time. Production exports should continue to use `gpu_ms` only when the value is actually measured on the declared accelerator.

## Sampling and uncertainty

Sample by request, stratified by scene, hour, device and declared cohort. Keep all variants for sampled requests. If inclusion rates differ, add an adapter that carries weights; v0.1 intentionally rejects the pretense that an unweighted result is representative.

Repeated requests from one user are dependent. LongSeqOps bootstraps users, not rows.

## Privacy

Raw histories never enter the LongSeqOps result artifact. Tokenize user/request IDs, keep replay exports in approved storage, apply retention policy, and publish only aggregated reports after privacy review.
