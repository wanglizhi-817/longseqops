# Roadmap

## Shipped in v0.3

- One-command MovieLens 100K/1M public benchmark
- Item-KNN and Markov sequence baselines
- Leave-last-one-out ranking and measured device wall-clock profiles
- Reproducible HTML value-cost report

## v0.4 — backbone adapters

- SASRec adapter through RecBole
- HSTU adapter against Meta's public implementation
- Amazon Reviews 2023 long-history protocol
- Container image and hosted benchmark artifact

## Later — attribution depth

- Time-band, action-type and source-band paired attribution
- User-weighted and traffic-weighted bootstrap
- Interaction-aware Shapley approximation
- Variant registry and report manifest

## Later — policy evaluation

- Inclusion weights, IPS and doubly robust estimators
- Request-level adaptive budget policy with safe offline evaluation
- Quality constraints beyond logloss: calibration, NDCG and business utility adapters

## Later — infrastructure

- Hardware profile registry across GPU/batch shapes
- Offline/online state parity agent
- Streaming state-age, cache and fallback monitoring
- Compression/retrieval/token-merge adapters

## v1.0 — organization standard

- Stable replay and policy-plan specifications
- At least two public backbone adapters
- An anonymized industrial cost-saving case study
- Shadow and rollback integration protocol

Non-goals: training another sequence backbone, estimating hardware cost from theory alone, or auto-deploying a policy from offline replay.
