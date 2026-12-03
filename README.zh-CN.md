<div align="center">
  <img src="docs/longseqops-hero.svg" alt="LongSeqOps" width="880" />
  <p><strong>只有历史行为产生回报时，才为它付出在线成本。</strong></p>
  <p><a href="README.md">English</a> · <a href="README.zh-CN.md">简体中文</a> · <a href="docs/technical-report.zh-CN.md">中文技术报告</a></p>
</div>

LongSeqOps 是工业长序列推荐的**边际收益与成本控制平台**。它不再笼统地问“序列越长是否越好”，而是回答：

> 哪一段历史、哪种行为、在哪类用户上产生了可信增益？它消耗多少特征存储、传输、GPU 时间和状态新鲜度预算？

仓库刻意**不提供合成 Demo 命令**。CLI 只接受现有训练/推理平台产生的冻结模型回放结果，不用玩具 Transformer 冒充工业落地。

## 为什么这是工业核心问题

把历史从 200 条扩展到 2,000、10,000 甚至 100,000 条，成本不仅是 attention FLOPs，还包括：

- 特征库读取和网络传输；
- GPU 显存、batch shape 与尾延迟；
- 离线用户状态的新鲜度和缓存命中；
- 多行为组成、负反馈和长期兴趣干扰；
- 状态改版时的用户级故障半径。

总体 AUC 涨点无法回答这些问题，也无法说明老历史对哪些人真正有价值。

## 严格实验合同

同一批请求、同一个冻结模型、同一标签窗口分别回放：完整历史、no-op、last-N、时间窗口、行为类型过滤、压缩历史或检索历史。只有 no-op 能逐请求复现完整历史分数，回放系统才有资格继续分析。

每行是一个 `(request_id, variant_id)`：

```text
request_id,user_id,cohort,label,variant_id,score,
history_events,history_bytes,gpu_ms,state_age_ms,
feature_timestamp_ms,request_timestamp_ms
```

## 已实现能力

- 未来特征泄漏、重复行、标签不一致、缺失 reference、负成本硬校验；
- 逐请求配对的 LogLoss/Brier 差异；
- 以用户为聚类单位的 bootstrap 置信区间；
- 真实 GPU ms、P95、读取字节、事件数和状态年龄；
- 全局与 cohort 质量—成本 Pareto 前沿；
- 离线用户状态过期切片；
- 在平均 GPU 预算和 cohort 质量置信上界护栏下，选择不同人群的历史策略；
- JSON/HTML 报告和正式数据契约。

## 生产使用

```bash
pip install -e .

longseqops validate /secure/frozen_replays.csv --reference full --noop noop

longseqops analyze /secure/frozen_replays.csv \
  --reference full --noop noop --bootstrap 2000 \
  --out-dir /secure/longseq_report

longseqops optimize /secure/longseq_report/analysis.json \
  --gpu-ms-budget 4.5 --max-cohort-loss-increase 0.002 \
  --out /secure/longseq_report/policy_plan.json
```

回放数据应留在公司批准的数据边界，禁止上传到 GitHub。接入前阅读[数据导出合同](docs/export-contract.md)。

## 为什么不是统一 max_len

重度复购、稀疏用户、冷用户、强 session 用户的长历史价值不同。统一长度会在一部分流量浪费 GPU，在另一部分流量损失质量。LongSeqOps 只能从已经真实回放并通过门禁的策略中选择，不会用公式臆造一个未测量策略；`noop` 只校验实验可信度，不会进入 Pareto 前沿或部署计划。

## 边界

- 不训练或复刻新的长序列 backbone；
- 不把离线回放包装成因果线上收益；
- 不用 `O(L²)` 公式替代目标硬件实测；
- 不允许不同请求集合间做伪配对；
- 不自动上线任何策略；
- 不把用户原始历史带出受控数据环境。

最终上线必须经历冻结回放、离线/在线状态 parity、shadow、canary、可回滚随机实验。完整步骤见[生产手册](docs/production-playbook.md)和[技术报告](docs/technical-report.zh-CN.md)。

## 许可证

MIT。
