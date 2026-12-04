# LongSeqOps

[English](README.md) | 简体中文 | [技术报告](docs/technical-report.zh-CN.md) | [数据合同](docs/export-contract.md)

<img src="docs/longseqops-hero.svg" alt="LongSeqOps 决策流程" width="100%" />

长序列推荐收益—成本公开 Benchmark 与生产评审工具。先在公开数据上一键复现，再用同一套证据合同接入公司的冻结回放。

## 一条命令跑真实公开数据

```bash
python3 -m pip install "git+https://github.com/wanglizhi-817/longseqops.git"

longseqops benchmark --dataset movielens-100k --model item-knn \
  --strategies full,last-20,last-50 \
  --out-dir artifacts/ml100k-itemknn
```

命令自动下载公开数据，输出 `benchmark.json`、通过校验的 `replays.csv`、带配对置信区间的 `analysis.json` 和可直接打开的 `report.html`。运行时只依赖 Python 标准库。

<img src="docs/movielens-100k-result.svg" alt="MovieLens 100K 历史收益与成本结果" width="100%" />

在仓库公布的 500 用户协议下，Item-KNN 的 `last-20` NDCG@10 为 0.3251，高于 full 的 0.2935；在记录机器上，中位计算时间约下降 60%。作为对照，一阶 Markov 三种长度均为 0.1493，因为它只使用最后一次转移。完整的[评测协议与单次实测结果](benchmarks/movielens-100k/README.md)可复核。

这里明确称为 public smoke benchmark：MovieLens 100K 不是超长序列数据，墙钟耗时不能跨机器比较，也不能据此宣称企业 GPU 节省。它解决的是外部用户无法运行项目的问题，生产结论仍必须来自真实模型、硬件和流量。

## 业务问题

把用户历史从 200 条扩展到 2,000 或 10,000 条，不代表所有请求都能获益。统一 `max_len` 往往同时造成两类问题：低价值流量浪费特征读取和 GPU，高敏感流量因过度截断损失质量。

LongSeqOps 回答三个上线问题：

1. 删除、压缩或检索部分历史后，质量损失是否可信；
2. 在目标硬件和真实 batch 下节省多少 GPU 时间与读取字节；
3. 在总预算和分人群质量护栏下，每类流量应采用哪个已测策略。

项目不训练长序列 backbone，也不根据理论 FLOPs 推算线上收益。

## 回放合同

每个请求必须在冻结模型和相同标签窗口下包含：

- `full`：完整历史 reference；
- `noop`：重复执行 full，用于验证回放系统；
- 已注册的 last-N、时间窗、行为过滤、压缩、检索或 cached-state 策略。

```text
request_id,user_id,cohort,label,variant_id,score,
history_events,history_bytes,gpu_ms,state_age_ms,
feature_timestamp_ms,request_timestamp_ms
```

缺少 `full/noop`、策略覆盖不完整、未来特征、非法数值或 no-op 不一致时，分析直接失败。原始用户历史不进入结果文件。

## 生产使用

```bash
python3 -m pip install -e .

longseqops validate /secure/frozen_replays.csv --reference full --noop noop

longseqops analyze /secure/frozen_replays.csv \
  --reference full --noop noop --bootstrap 2000 \
  --out-dir /secure/longseq_review

longseqops optimize /secure/longseq_review/analysis.json \
  --gpu-ms-budget 4.5 \
  --max-cohort-loss-increase 0.002 \
  --out /secure/longseq_review/policy_plan.json
```

仓库不提供合成的生产证据命令。公开 Benchmark 使用真实数据；生产 CLI 面向模型平台导出的真实回放结果。

## 天猫复购真实数据证据适配器

项目提供阿里云天池“天猫重复购买预测”的严格证据导入器，用真实用户—商家复购标签研究：

```text
历史长度 × 行为类型 × 复购周期 × 用户人群
```

模型平台必须先对 registry 中的 `full/noop/last-N/时间窗/strong-intent/target-transition/cycle-aware` 策略执行冻结回放，并导出真实硬件 profile：

```bash
longseqops tmall-import /secure/train_format1.csv /secure/profiled_predictions.csv \
  --registry benchmarks/tmall-repeat/policy-registry.json \
  --out /secure/tmall_replays.csv
```

导入器拒绝缺失官方标签、策略覆盖不一致、以及模型/策略/hardware profile 版本混用。它不读取行为日志、不训练模型、也不替模型平台生成各策略分数；在这些外部回放真正完成前，它只是证据适配器，不是完整 benchmark runner。数据不随仓库分发。完整方案见[天猫复购实验设计](docs/tmall-repeat-breakthrough.zh-CN.md)。

## 决策输出

| 输出 | 用途 |
|---|---|
| paired LogLoss/Brier | 同请求比较历史策略，避免样本集合混杂 |
| 用户聚类 bootstrap CI | 避免把同一用户的重复请求当独立样本 |
| 全局/cohort Pareto 前沿 | 排除同时更贵、更差的策略 |
| state-age 分桶策略对比 | 判断 cached state 陈旧时哪种策略仍有效 |
| 预算优化计划 | 在流量加权 GPU 预算内选择每个 cohort 的已测策略 |

质量门禁使用损失增量置信区间上界，不只看均值。`noop` 只用于回放资格校验，不进入 Pareto 前沿或部署计划。

## 给 Leader 的收益口径

上线汇报应使用可核验的资源与质量指标：

- 流量加权 GPU ms、P95/P99 延迟和显存；
- 特征读取字节、缓存命中和状态年龄；
- 相对 full 的质量损失置信上界；
- 不同 cohort 的策略覆盖和 fallback；
- 在质量护栏内节省的 GPU 卡时或避免的扩容成本。

离线计划不是上线授权。必须依次经过状态 parity、shadow、canary 和随机实验。

## 当前边界

- 当前版本使用回放样本中的 cohort 流量占比；差异抽样需要 inclusion weight；
- GPU ms 只能在相同硬件、batch 和并发配置内比较；
- 回放无法观察用户、供给和策略反馈；
- 当前优化是 cohort 级，不是请求级自适应策略；
- 尚未发布真实企业数据案例，因此不声称线上节省。

```bash
make test
```

路线图见 [ROADMAP.md](ROADMAP.md)，许可证为 MIT。
