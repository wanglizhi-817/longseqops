# Changelog

## 0.3.1 — 2026-12-04

- Pin and verify SHA-256 for MovieLens 100K and 1M before extracting downloaded archives
- Keep ZIP path-traversal rejection as a second independent dataset-ingestion guard

## 0.3.0 — 2026-12-04

- Add a one-command public benchmark that downloads MovieLens 100K/1M and produces replay, analysis and HTML evidence artifacts
- Add two dependency-free sequence baselines: item co-occurrence KNN and first-order Markov transitions
- Measure full, last-N and no-op policies with leave-last-one-out ranking, sampled negatives and real wall-clock profiles
- Publish a reproducible 500-user MovieLens 100K result while explicitly limiting it to a harness smoke benchmark
- Return concise CLI errors for invalid datasets, strategies, cache paths and malformed inputs

## 0.2.1 — 2026-12-04

- Correct the Tmall integration claim: it qualifies externally produced replays but does not yet train models or construct history policies
- Emit the adapter capability scope in every import manifest

## 0.2.0 — 2026-12-04

- Add a strict Tianchi Tmall repeat-buyer evidence adapter for externally profiled frozen-policy predictions
- Add a versioned length × behavior × cadence policy registry and real-data experiment protocol
- Reject missing labels, incomplete variants, and mixed model, policy-registry or hardware versions
- Replace the README banner with a decision-flow visualization

## 0.1.1 — 2026-12-04

- Compare all measured history policies within each reference state-age bucket
- Require positive bootstrap iterations for decision-grade uncertainty
- Rewrite documentation around replay evidence, measurable capacity savings and explicit deployment boundaries

## 0.1.0 — 2026-12-04

- Frozen-model matched replay schema and hard validation gates
- Mandatory no-op score/history/state parity qualification and malformed-export rejection
- Paired logloss/Brier analysis and user-cluster bootstrap intervals
- Global/cohort value-cost Pareto frontiers and state-age slices
- Conservative cohort policy optimization under measured GPU budget and cluster-bootstrap CI quality gates
- Bilingual documentation, export contract and production rollout playbook
