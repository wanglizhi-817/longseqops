<div align="center">
  <img src="docs/longseqops-hero.svg" alt="LongSeqOps" width="880" />
  <p><strong>Pay for history only when history pays back.</strong></p>
  <p><a href="README.md">English</a> · <a href="README.zh-CN.md">简体中文</a> · <a href="docs/technical-report.zh-CN.md">Technical report / 技术报告</a></p>
  <p><img alt="CI" src="https://github.com/wanglizhi-817/longseqops/actions/workflows/ci.yml/badge.svg" /> <img alt="Python" src="https://img.shields.io/badge/python-3.10%2B-2563eb" /> <img alt="license" src="https://img.shields.io/badge/license-MIT-16a34a" /></p>
</div>

LongSeqOps is an evidence and budget control plane for production long-sequence recommenders. It answers the question model papers usually leave to every platform team:

> Which parts of user history produce statistically credible ranking value, for which cohorts, and at what measured storage and GPU cost?

This repository deliberately has **no synthetic demo command**. Its CLI consumes frozen-model replay exports from your existing trainer/inference stack. It does not claim that a toy Transformer proves industrial value.

## The production problem

Increasing history from 200 to 2,000 or 100,000 events changes more than attention FLOPs. It changes feature-store bytes, network transfer, cache freshness, GPU memory, batching, p95/p99 latency and failure blast radius. An overall AUC improvement cannot tell whether old views, recent purchases, negative feedback or one user cohort paid for that cost.

LongSeqOps establishes a matched experiment:

```text
locked requests + frozen model + identical labels
        │
        ├── full history (reference)
        ├── no-op replay (harness invariant)
        ├── last-N / time-window / event-type policies
        └── compressed or retrieved history policy
                       ↓
paired quality delta + user-cluster CI + measured cost + cohort frontier
                       ↓
budget-constrained policy plan + shadow/online gates
```

## What v0.1 provides

- Hard data gates: duplicate request-policy rows, missing reference, inconsistent labels, future-feature leakage and negative costs.
- No-op invariant: the replay harness must reproduce reference scores before any conclusion is accepted.
- Paired deltas: every policy is compared on the exact same request.
- User-cluster bootstrap: repeated requests from one user remain together.
- Real cost columns: event count, bytes read, GPU milliseconds, p95 GPU time and cached-state age.
- Global and cohort Pareto frontiers over logloss and measured GPU cost.
- Staleness slices for offline/online user-state freshness.
- A cohort-aware optimizer that chooses one history policy per cohort under a traffic-weighted GPU budget and cluster-bootstrap CI guardrail.
- Machine-readable JSON, standalone HTML and a formal replay-row schema.

## Production quickstart

First generate replays inside your own approved model environment. One row represents one request evaluated under one history policy.

```text
request_id,user_id,cohort,label,variant_id,score,
history_events,history_bytes,gpu_ms,state_age_ms,
feature_timestamp_ms,request_timestamp_ms
```

Then run:

```bash
pip install -e .

longseqops validate /secure/path/frozen_replays.csv \
  --reference full --noop noop

longseqops analyze /secure/path/frozen_replays.csv \
  --reference full --noop noop --bootstrap 2000 \
  --out-dir /secure/path/longseq_report

longseqops optimize /secure/path/longseq_report/analysis.json \
  --gpu-ms-budget 4.5 --max-cohort-loss-increase 0.002 \
  --out /secure/path/longseq_report/policy_plan.json
```

See the [export contract](docs/export-contract.md) before instrumenting a replay. Never upload production exports to GitHub.

## Why a cohort policy instead of one max length

Long history is not equally valuable to every request. Heavy repeat buyers, sparse users, cold users and session-driven users can have different value curves. A single global `max_len` either wastes compute or harms sensitive cohorts. LongSeqOps chooses among **already replayed, approved policies**; it never invents an unmeasured policy.

## What this does not do

- It does not train HSTU, LONGER, SIM or another sequence backbone.
- It does not infer causal online lift from logged replay.
- It does not estimate GPU cost from sequence length; cost must come from the target hardware/profiler.
- It does not accept unpaired comparisons across different request sets.
- It does not deploy a policy automatically.
- It does not move raw user histories outside the organization's approved boundary.

## Required rollout

The generated plan is a proposal, not a deployment authorization. Required gates are frozen replay, offline/online state parity, shadow traffic, canary with rollback and a randomized experiment. Monitor ranking quality, p95/p99 latency, cache miss, state age, bytes read, GPU memory, batch efficiency and business/experience guardrails.

## Research and engineering roadmap

- Event-band Shapley approximations and interaction effects.
- Doubly robust online policy evaluation for adaptive history budgets.
- Hardware profile registry across GPU generations and batch shapes.
- Sequence-compression adapters and target-aware retrieval evaluation.
- Streaming state parity and automatic drift alarms.
- Request-level adaptive budget policy with safe exploration.

See [ROADMAP.md](ROADMAP.md), [production playbook](docs/production-playbook.md) and [technical report](docs/technical-report.zh-CN.md).

## License

MIT.
