# MovieLens 100K public smoke benchmark

This benchmark exists to prove that a new user can run the complete LongSeqOps workflow without company data. It is not an ultra-long-history dataset and it does not support an enterprise capacity-saving claim.

## Protocol

- Source: GroupLens MovieLens 100K
- Positive interactions: rating >= 4
- Split: each eligible user's last positive event is held out
- Eligibility: at least 20 earlier positive events
- Candidates: one held-out positive plus 99 unseen sampled negatives
- Users: 500, sampled with seed 17
- Policies: full, last 20, last 50, plus an identical no-op qualification replay
- Models: dependency-free item co-occurrence KNN and first-order Markov transition
- Cost: median Python wall-clock time over three repeats on macOS arm64; values are not portable

## Observed result

One recorded run on macOS arm64 with Python 3.13.13 is shown below. Ranking metrics are deterministic for the seed; timing is an observed sample and will move with load and hardware.

| Model | Policy | Recall@10 | NDCG@10 | Median compute ms |
|---|---|---:|---:|---:|
| Item-KNN | full | 0.5540 | 0.2935 | 0.7095 |
| Item-KNN | last 20 | **0.5920** | **0.3251** | **0.2861** |
| Item-KNN | last 50 | 0.5540 | 0.2941 | 0.6756 |
| Markov | full | 0.2160 | 0.1493 | 0.0112 |
| Markov | last 20 | 0.2160 | 0.1493 | 0.0110 |
| Markov | last 50 | 0.2160 | 0.1493 | 0.0108 |

The result is model-dependent. Item-KNN benefits from removing older interactions in this sampled setting; first-order Markov does not use history beyond the last event, so truncation cannot change ranking quality. This is the intended conclusion: measure marginal history value per model and cohort instead of assuming a universal maximum length.

Re-run with:

```bash
longseqops benchmark --dataset movielens-100k --model item-knn \
  --strategies full,last-20,last-50 --out-dir artifacts/ml100k-itemknn
```

Exact timing will vary by machine. Ranking results are deterministic for the declared seed.
