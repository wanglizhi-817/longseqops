# Contributing

LongSeqOps accepts contributions that improve the evidence and decision contract.

1. State the production decision, not only the model name.
2. Never upload real user histories, identifiers or proprietary model scores.
3. Keep comparisons paired on the same requests.
4. Include a no-op parity test and a failure test.
5. Separate replay sensitivity, hardware measurement and online causal results.
6. Report hardware, batch shape, model/state version and data dates.
7. Run `make test`.

Optional ML/platform dependencies belong in adapters. The core analysis remains dependency-free and reviewable.
