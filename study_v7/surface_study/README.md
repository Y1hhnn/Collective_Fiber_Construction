# 实验索引

[研究路线](Project-Design.md) · [快速复现](../../README.md) · [代码与数据](../README.md)

| 研究阶段 | 可复核内容 | 记录 |
| --- | --- | --- |
| A0 · 材料计量 | 按原始铺设长度分配质量，比较网格分辨率 | [计量与校准](Density-Pilot.md) |
| A0 · 接合基线 | 对照无接合、随机接合和局部接合规则 | [接合验证](Joining-Baseline-Validation.md) |
| A0 · 材料累积 | 独立测试每台 4 至 20 趟，比较读取和遮蔽旧材料 | [趟数扩展](Pass-Extension.md) |
| A1 · 双平台验证 | 统一固定臂和移动平台的动作、观测、目标与统计单位 | [基线报告](A1-Baseline-Validation.md) |

A0 是探索性试验，部分表格保留历史诊断指标。当前评价以 A1 的 Density TV Error 和 Target Swap Penalty 为准。预测模型训练和正式对照留待后续阶段。

## A1 结果

[协议](a1/protocol.json) · [开发集](data/a1/development_means.csv) · [验证集](data/a1/means.csv) · [配对区间](data/a1/contrasts.csv) · [单元范围](data/a1/support.csv) · [审计](data/a1/audit.json)

## 补充几何检查

球面检查用于估计锚固方式对可达深度的影响。它使用独立的几何与计量参数，结果见[双经圈](data/ring_only_means.csv)和[锚固对照](data/sphere_anchor_means.csv)。在 `study_v7` 下运行以下命令。

```sh
python3 -m surface_study.ring_only_check rerun/ring_only.csv
python3 -m surface_study.sphere_anchors rerun/sphere_anchor.csv --checks
```
