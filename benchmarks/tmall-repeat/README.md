# Tmall repeat-buyer evidence adapter

This adapter joins official Tianchi Tmall repeat-buyer labels with externally produced history-policy replays. The dataset is not redistributed. Download it under the Tianchi terms and keep it outside the repository.

The repository does not yet read the raw behavior log, train a model, construct policy-specific features, or run target-hardware inference. Those steps belong to the model harness. Calling this a completed benchmark before they exist would overstate the implementation.

The proposed experiment tests a value surface rather than another arbitrary backbone:

```text
history length × behavior selection × repurchase cadence × user cohort
```

The declared policies are in `policy-registry.json`. A model harness must freeze model weights and export one prediction per `(user_id, merchant_id, variant_id)` with:

```text
user_id,merchant_id,variant_id,score,
history_events,history_bytes,gpu_ms,state_age_ms,
feature_timestamp_ms,request_timestamp_ms,
model_version,policy_version,hardware_profile
```

`history_bytes` and `gpu_ms` must be measured at the target model boundary. Do not estimate them from sequence length. `full` and `noop` must use identical state and reproduce the same score.

Import and qualify the evidence:

```bash
longseqops tmall-import /secure/train_format1.csv /secure/profiled_predictions.csv \
  --registry benchmarks/tmall-repeat/policy-registry.json \
  --out /secure/tmall_replays.csv

longseqops analyze /secure/tmall_replays.csv \
  --bootstrap 2000 --out-dir /secure/tmall_longseq_report
```

This is an evidence-adapter contract, not a completed benchmark or production proof. A release decision still requires the raw-log policy builder, company model, serving profile, traffic mix, state builder, shadow traffic, and online experiment.
