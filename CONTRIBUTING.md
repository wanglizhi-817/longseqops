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

## Public benchmark contributions

A model or dataset adapter is reviewable only when the pull request includes:

- one command that runs from a clean environment;
- an official dataset source, license/terms link and checksum where redistribution permits;
- time-ordered train/evaluation separation and an explicit negative-sampling policy;
- deterministic ranking results for a fixed seed;
- measured runtime metadata without relabeling CPU time as GPU time;
- a tiny offline fixture used only for CI plus a separately documented real-data run;
- a claim boundary stating what the public result cannot prove.

Do not add another model solely to increase the model count. Explain which history-value hypothesis it tests and how its consumption pattern differs from existing adapters.
