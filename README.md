# LongSeqOps

English | [简体中文](README.zh-CN.md) | [Technical report](docs/technical-report.zh-CN.md) | [Replay contract](docs/export-contract.md)

<img src="docs/longseqops-hero.svg" alt="LongSeqOps decision flow" width="100%" />

A reproducible value-cost benchmark and production review tool for long-sequence recommenders. Start on public data, then bring the same evidence contract to frozen production replays.

## Run a real benchmark in one command

```bash
python3 -m pip install "git+https://github.com/wanglizhi-817/longseqops.git"

longseqops benchmark --dataset movielens-100k --model item-knn \
  --strategies full,last-20,last-50 \
  --out-dir artifacts/ml100k-itemknn
```

The command downloads the public dataset and writes `benchmark.json`, validated `replays.csv`, paired-confidence `analysis.json`, and a self-contained `report.html`. It has no runtime dependency outside the Python standard library.

<img src="docs/movielens-100k-result.svg" alt="MovieLens 100K history value and cost result" width="100%" />

On the checked-in 500-user protocol, Item-KNN `last-20` reached 0.3251 NDCG@10 versus 0.2935 for full history while median measured compute fell by roughly 60% on the recorded machine. A first-order Markov model stayed at 0.1493 for every length because it only consumes the final transition. See the exact [protocol and observed run](benchmarks/movielens-100k/README.md).

This is deliberately labeled a public smoke benchmark: MovieLens 100K is not ultra-long, wall-clock timing is machine-specific, and the result is not an enterprise GPU-saving claim. Its job is to make the harness independently reproducible before production evidence is admitted.

## Problem

Increasing history from hundreds to thousands of events does not help every request. One global `max_len` wastes feature I/O and GPU on low-value traffic while harming history-sensitive users when the cap is too small.

LongSeqOps answers three release questions:

1. What paired quality loss follows from truncating, filtering, compressing, retrieving, or caching history?
2. What GPU time and model-boundary bytes are saved on the target serving profile?
3. Which measured policy should each declared cohort use under a total budget and quality-confidence guardrail?

It does not train a sequence backbone or infer serving cost from theoretical FLOPs.

## Replay contract

Every frozen-model request must include `full`, an identical `noop` qualification replay, and every registered policy:

```text
request_id,user_id,cohort,label,variant_id,score,
history_events,history_bytes,gpu_ms,state_age_ms,
feature_timestamp_ms,request_timestamp_ms
```

Missing coverage, future features, malformed values, or request-level no-op mismatch are hard failures. Raw histories do not enter the result artifact.

## Run on production replays

```bash
python3 -m pip install -e .

longseqops validate /secure/frozen_replays.csv --reference full --noop noop

longseqops analyze /secure/frozen_replays.csv \
  --reference full --noop noop --bootstrap 2000 \
  --out-dir /secure/longseq_review

longseqops optimize /secure/longseq_review/analysis.json \
  --gpu-ms-budget 4.5 --max-cohort-loss-increase 0.002 \
  --out /secure/longseq_review/policy_plan.json
```

There is no synthetic production-evidence command. The public benchmark is real data; the production path expects replay evidence from an existing model platform.

## Real-data Tmall evidence adapter

The Tianchi Tmall repeat-buyer adapter qualifies a declared value surface over history length, behavior selection, repurchase cadence, and user cohorts. The data are not redistributed. A model platform must export frozen-policy predictions with measured target-hardware profiles before import:

```bash
longseqops tmall-import /secure/train_format1.csv /secure/profiled_predictions.csv \
  --registry benchmarks/tmall-repeat/policy-registry.json \
  --out /secure/tmall_replays.csv
```

The importer rejects missing labels, incomplete policy coverage, and mixed model, registry, or hardware versions. It does not read behavior logs, train a model, or produce policy scores; until an external model harness does that work, this is an evidence adapter rather than a benchmark runner. See the [adapter contract](benchmarks/tmall-repeat/README.md) and [Chinese experiment design](docs/tmall-repeat-breakthrough.zh-CN.md).

## Decision outputs

- Paired LogLoss/Brier deltas with user-cluster bootstrap intervals.
- Global and cohort quality-cost Pareto frontiers.
- State-age buckets with within-request policy comparisons.
- Conservative cohort policy selection under traffic-weighted measured GPU cost.
- Quality gating on the loss-increase confidence upper bound, not only its mean.

`noop` qualifies the harness and is never deployable.

## Production benefit and release boundary

Report traffic-weighted GPU ms, tail latency, bytes read, cache/state age, the quality-loss confidence bound, fallback rate, and avoided GPU capacity. The output is a proposal, not deployment authorization. State parity, shadow traffic, a rollback-tested canary, and a randomized experiment remain mandatory.

The current release uses replay-sample cohort shares; unequal sampling needs inclusion weights. Hardware measurements are not portable across accelerators, batches, or concurrency. Replay does not capture user and supply feedback. The current optimizer is cohort-level, and no public enterprise case study is claimed.

```bash
make test
```

See [ROADMAP.md](ROADMAP.md). MIT licensed.
