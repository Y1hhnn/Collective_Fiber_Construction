# 实验索引

[研究路线](Project-Design.md) · [快速复现](../README.md) · [代码与数据](../CODEBASE.md) · [绘图 Notebook](../Figures.ipynb)

| 研究阶段 | 可复核内容 | 记录 |
| --- | --- | --- |
| A0 · 材料计量 | 按原始铺设长度分配质量，比较网格分辨率 | [计量与校准](Density-Pilot.md) |
| A0 · 接合基线 | 对照无接合、随机接合和局部接合规则 | [接合验证](Joining-Baseline-Validation.md) |
| A0 · 材料累积 | 独立测试每台 4 至 20 趟，比较读取和遮蔽旧材料 | [趟数扩展](Pass-Extension.md) |
| A1 · 双平台验证 | 统一固定臂和移动平台的动作、观测、目标与统计单位 | [基线报告](A1-Baseline-Validation.md) |
| A2 · 材料反馈与接合 | 趟数、无接合重放、等夹扣密度和单步观测干预 | [Study I 开发实验](A2-Material-Stigmergy.md) |
| A3 · 反事实预测 | 选路与接合的单步对照、模型冻结和全程验证 | [Study II 开发实验](A3-Counterfactual-Prediction.md) |
| A4 · 主实验 | 正式测试集上的两项研究、平台与图案交互、等夹扣数对照 | [主实验报告](A4-Main-Experiments.md) |
| A5 · 补充验证 | 双经圈球面迁移、四臂运动、曲面避让与 Robotarium 本地复验 | [A5 报告](A5-Geometry-Validation.md) |

A0 是探索性试验，部分表格保留历史诊断指标。当前评价以 A1 的 Density TV Error 和 Target Swap Penalty 为准。A4 的 500 个测试种子与前面各阶段互不重叠。

## A5 结果

[方案](a5/protocol.json) · [球面目标](a5/sphere.json) · [轨迹审计](data/a5/audit.json) · [几何示例](data/a5/A5-Geometry.png) · [验证图](data/a5/A5-Validation.png)

- 几何　[均值](data/a5/geometry_means.csv) · [效应差](data/a5/geometry_effects.csv) · [用料](data/a5/material.csv)
- 运动　[完工与等待](data/a5/completion.csv) · [均值](data/a5/motion_means.csv) · [配对差](data/a5/motion_effects.csv) · [网格复核](data/a5/mesh.json)
- Robotarium　[指定起点](data/a5/planar_summary.csv) · [随机驶入](data/a5/approach_summary.csv)

## A4 结果

[方案](a4/protocol.json) · [样本量灵敏度](a4/precision.csv) · [全部校正检验](data/a4/tests.csv) · [审计](data/a4/audit.json) · [主图](data/a4/A4-Main.png) · [分目标与选点](data/a4/A4-Targets.png)

- Study I　[均值](data/a4/study_i_means.csv) · [配对差](data/a4/study_i_contrasts.csv) · [分期干预](data/a4/temporal.csv)
- Study II　[均值](data/a4/study_ii_means.csv) · [配对差](data/a4/study_ii_contrasts.csv) · [行动均值](data/a4/action_means.csv) · [单步诊断](data/a4/diagnostics.csv)

## A3 结果

[配置](data/a3/protocol.json) · [模型](data/a3/models.json) · [动作诊断](data/a3/diagnostics.csv) · [均值](data/a3/means.csv) · [配对差](data/a3/contrasts.csv) · [审计](data/a3/audit.json) · [主图](data/a3/A3-Prediction.png)

## A2 结果

[协议](data/a2/protocol.json) · [均值](data/a2/means.csv) · [配对差与交互](data/a2/contrasts.csv) · [分期干预](data/a2/temporal.csv) · [审计](data/a2/audit.json) · [主图](data/a2/A2-Study-I.png)

## A1 结果

[协议](a1/protocol.json) · [开发集](data/a1/development_means.csv) · [验证集](data/a1/means.csv) · [配对区间](data/a1/contrasts.csv) · [单元范围](data/a1/support.csv) · [审计](data/a1/audit.json)

## 补充几何检查

球面检查用于估计锚固方式对可达深度的影响。它使用独立的几何与计量参数，结果见[双经圈](data/ring_only_means.csv)和[锚固对照](data/sphere_anchor_means.csv)。在仓库根目录运行以下命令。

```sh
python3 -m surface_study.ring_only_check rerun/ring_only.csv
python3 -m surface_study.sphere_anchors rerun/sphere_anchor.csv --checks
```
