# LongSeqOps：工业长序列推荐边际收益与成本控制平台

**技术报告 v0.3.0 · 2026-12-04**

## 摘要

工业推荐正在从数百条行为扩展到数千乃至十万级用户历史。现有工作主要优化长序列模型结构和计算效率，但业务团队仍缺少统一方法回答：增加的历史究竟在哪些请求、人群和行为上产生收益；收益是否具有统计可信度；它消耗多少特征存储、网络传输、GPU 时间和状态新鲜度；以及在有限预算下应为不同用户选择何种历史策略。

LongSeqOps 将工业问题定义为冻结模型、锁定请求的配对回放。模型平台对同一请求分别执行完整历史、no-op、last-N、时间窗、行为过滤、压缩或检索策略，记录概率输出和真实成本。平台执行数据门禁、逐请求质量差异、用户聚类 bootstrap、全局/人群 Pareto 前沿、状态过期分析，并在平均 GPU 预算和 cohort 质量约束下选择已测量策略。它不发明另一个生产长序列 backbone，也不把序列长度公式当作真实成本。

为了让外部用户在没有公司日志时验证整个链路，v0.3 增加公开 smoke benchmark：自动获取 MovieLens、执行 leave-last-one-out、训练无依赖 Item-KNN/Markov 基线、构造 full/no-op/last-N 配对回放并生成排名—成本报告。该路径验证工具可运行性，不替代企业模型、目标 GPU 和线上实验。

## 0. 公开可复现基线

MovieLens 100K 协议选取至少有 21 个高评分行为的用户，最后一个行为作为正例，从未交互物料中固定采样 99 个负例。仓库公布的 500 用户、seed 17 结果显示：Item-KNN 的 last-20 NDCG@10 为 0.3251，full 为 0.2935；一阶 Markov 的三种历史长度均为 0.1493。前者说明更短的兴趣窗口可能同时降低噪声和计算，后者说明不消费长历史的模型不可能从长度增加中获益。

墙钟时间只在同一机器和进程内用于 smoke 对比，不能换算为线上 GPU 节省。MovieLens 100K 也不是超长序列数据集。公开基线的作用是暴露数据处理、时间切分、负采样、tie 处理、no-op 资格和报告生成问题；工业结论仍由后续冻结回放产生。

## 1. 工业问题

长序列扩展同时影响五个系统：行为日志和特征存储、状态构建、网络传输、GPU 训练/推理，以及在线缓存。简单比较 `max_len=200` 和 `max_len=2000` 的模型指标存在多重混杂：训练样本、模型收敛、请求集合、硬件 batch、特征新鲜度和状态构建可能同时变化。

工业决策需要拆成两个问题：

1. 在冻结模型下，删除或压缩某部分历史会造成多少配对质量损失？
2. 在目标硬件和真实 batch 下，该策略节省多少端到端成本？

只有第一步和第二步都通过，才值得训练新架构或进入线上实验。

## 2. 行业进展

字节 LONGER 通过 global token、token merge、混合 attention、KV cache 和训练/服务工程优化扩展长序列，并披露已部署到十余个广告、电商场景。Meta 将重型离线用户模型与轻量在线 target interaction 分离，以缓存用户表征控制请求时延；其公开经验还强调多行为组成比单一行为的同质长序列更有价值。2026 年 SequenceO1 等工作继续把上下文推进到 100K，同时指出原始特征存储、传输和重复处理已经与 attention 复杂度同等重要。

这些结果证明长序列是主航道，也说明缺少的不是又一个公开模型复现，而是可跨模型、硬件和场景复用的收益—成本证据层。

## 3. 实验合同

每个请求必须包含一个 `full` reference 和一个 `noop`。No-op 消费完全相同的历史、状态和模型，仅重复执行回放；其分数、事件数、字节、特征时间和状态年龄必须逐请求一致。该门禁用于检测非确定性预处理、状态漂移、错误 join 和模型版本混用。

其他 variant 只能改变历史策略。所有 variant 共享请求、用户、cohort、标签、模型权重和 outcome 窗口。特征时间不得晚于请求时间。比较必须是配对的，禁止分别抽取两批请求后比较平均 AUC。

## 4. 质量度量

对请求 `i` 和策略 `p`，二分类 logloss 为：

```text
ℓᵢ,p = −yᵢ log(sᵢ,p) − (1−yᵢ) log(1−sᵢ,p)
Δᵢ,p = ℓᵢ,p − ℓᵢ,full
```

`Δ>0` 表示相对完整历史退化。平台同时报告 Brier score。置信区间以用户为 cluster bootstrap 单位，使同一用户的重复请求共同被抽样，避免把相关请求当作独立样本而低估不确定性。

当前版本只报告采样不确定性，不声称解决曝光偏差或线上因果。后续应为差异抽样加入 inclusion weight，并为自适应策略加入 IPS/DR。

## 5. 成本度量

每条回放记录实际消费的事件数、模型边界字节、GPU ms、P95 GPU ms 和缓存状态年龄。GPU 成本必须来自目标硬件与目标 batch regime，不能由 `O(L²)` 或理论 FLOPs 推导。

完整成本还包括特征库 QPS、网络流量、状态构建 CPU/GPU、缓存容量、GPU memory、batch occupancy、queueing 和超时。当前数据合同聚焦最小可比集合，后续通过 adapter 扩展 profiler 字段。

## 6. 人群 Pareto 前沿

一个策略只有在不存在另一个策略同时具有更低 logloss 和更低 GPU ms 时，才属于 Pareto 前沿。平台分别计算全局和 cohort 前沿，因为长历史对重度复购、稀疏、冷启动、强 session 用户的价值可能完全不同。

统一 `max_len` 往往在低价值人群浪费资源，同时伤害高敏感人群。LongSeqOps 因此允许每个预声明 cohort 选择一个已经回放的策略，但 cohort 必须在 outcome 前确定，禁止根据实验结果事后切人群。

## 7. 预算优化

设 cohort `c` 的流量权重为 `w_c`，候选策略为 `p`，回放 loss 与 GPU cost 分别为 `L_{c,p}`、`G_{c,p}`。平台求解：

```text
min Σ_c w_c L_{c,p(c)}
s.t. Σ_c w_c G_{c,p(c)} ≤ B
     L_{c,p(c)} − L_{c,full} ≤ ε_c
```

当前版本使用离散成本动态规划，并采用向上取整的保守预算单元，防止浮点取整让计划越过 GPU 上限。动态规划在每个 cohort 后同时执行预算剪枝和支配状态剪枝，避免候选策略增多时状态爆炸。质量约束使用用户聚类 bootstrap 的损失增量置信区间上界，而不是只看均值；`noop` 只用于回放资格校验，永远不能成为部署候选。

优化器不会插值未测试长度，也不会自动部署。输出计划必须经过状态 parity、shadow、canary 和随机实验。

## 8. 状态新鲜度

将重型序列模型移到异步离线层会降低请求时延，但引入状态陈旧。LongSeqOps 按 `state_age_ms` 切分 reference loss，识别“模型长了但用户状态旧了”的反向收益。生产环境还应记录状态构建失败、fallback、缓存 miss 和最后事件时间。

## 9. 生产接入

推荐采样 0.1%–1% 请求，按场景、小时、设备和预声明 cohort 分层；抽中请求后保留全部 variant。成熟标签回填后，在批准环境运行分析。报告必须携带数据日期、模型、状态 builder、硬件、batch、variant registry、代码 commit 和 bootstrap 配置。

上线门禁依次为：no-op qualification、冻结回放、离线/在线状态 parity、shadow、0.1%–1% canary、功效分析后的随机实验、分批放量。必须预演回滚到 `full`。

## 10. 已知边界

- 冻结回放不包含用户和供给反馈；
- LogLoss 改善不自动等价于业务长期价值；
- GPU ms 在不同硬件、batch 和并发下不可直接迁移；
- 预定义 cohort 策略不是请求级最优；
- 压缩策略可能改变语义，不应只看事件数量；
- 状态 builder 与模型共同决定结果，不能单独归因给 backbone。

## 11. 下一阶段研究

1. 时间段、行为类型、来源的 Shapley 近似与交互项；
2. 请求级动态预算与安全探索；
3. 自适应策略的 IPS/DR 离线评价；
4. 压缩、检索、token merge、cached state 的统一 adapter；
5. 跨 GPU/批形的硬件 profile registry；
6. 流式状态 parity、漂移告警和自动回滚；
7. 长序列收益 scaling law：数据、长度、深度和成本联合拟合。

## 12. 组织与晋升价值

晋升级成果不是“把 max_len 调大”，而是建立公司级长序列资源分配机制：所有场景用同一实验合同回答历史价值；模型、特征、平台和业务共享成本口径；GPU 扩容有证据；低收益历史可以安全压缩；高价值 cohort 获得资源保护；线上策略可监控和回滚。

可量化组织指标包括：接入场景、覆盖 QPS、节省 GPU/特征带宽、质量护栏、实验命中率、状态事故减少、诊断时长和策略复用率。

## 参考资料

1. ByteDance, LONGER: <https://arxiv.org/abs/2505.04421>
2. Meta, Multi-stage sequence modeling: <https://engineering.fb.com/2026/08/05/ml-applications/from-user-sequences-to-scaling-laws-a-multi-stage-architecture-for-metas-ads-ranking/>
3. Meta, Sequence learning: <https://engineering.fb.com/2024/11/19/data-infrastructure/sequence-learning-personalized-ads-recommendations/>
4. Meta, Adaptive Ranking Model: <https://engineering.fb.com/2026/03/31/ml-applications/meta-adaptive-ranking-model-bending-the-inference-scaling-curve-to-serve-llm-scale-models-for-ads/>
5. Meta Generative Recommenders / HSTU: <https://github.com/meta-recsys/generative-recommenders>
6. SequenceO1: <https://arxiv.org/abs/2609.08443>
