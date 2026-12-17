# Collective Fiber Construction

MAE 6870 · Engineering Collective Intelligence · Yihan Zhao

四台机器人在圆柱模具上各铺设一根连续纤维。每台往返铺设 12 趟，每趟 24 步，共 1,152 段。移除模具后，两端固定环和交叉处的夹扣共同约束纤维。研究关注两个问题。机器人能否借助同伴留下的材料协调建造？在选路或接合前预测局部动作的后果，能否进一步改善脱模后的三维材料分布？

[研究设计](surface_study/Project-Design.md) · [A5 几何与执行验证](surface_study/A5-Geometry-Validation.md) · [A4 主实验](surface_study/A4-Main-Experiments.md) · [绘图 Notebook](Figures.ipynb) · [A3 反事实预测](surface_study/A3-Counterfactual-Prediction.md) · [A2 材料反馈与接合](surface_study/A2-Material-Stigmergy.md) · [A1 验证报告](surface_study/A1-Baseline-Validation.md) · [实验索引](surface_study/README.md) · [执行示例](examples/README.md)

## A4 主实验 · 500 个独立测试种子

**材料反馈的作用随运动范围和接合条件改变。** 在 12 趟、30% 随机接合下，读取同伴早期铺料使 Fixed 的平均密度误差增加 2.57 个百分点，使 Mobile 降低 4.01 个百分点。移除夹扣后，Mobile 的效应变为增加 4.07 个百分点。

![四个机器人在两平台上的材料反馈、预测选路与接合效应](surface_study/data/a4/A4-Main.png)

与反应式选路和接合相比，同时启用 PR 与 PJ 使 Fixed 的 TV 降低 5.41 个百分点。Mobile 上，PR 使目标交换代价升高 0.44 个百分点，平均 TV 的变化区间包含零。PJ 使 TV 降低 0.75 个百分点，同时使交换代价下降 1.23 个百分点。图中前三幅越低越好，第四幅越高越好。

[主实验报告](surface_study/A4-Main-Experiments.md) · [运行前方案](surface_study/a4/protocol.json) · [配对检验与 Holm 校正](surface_study/data/a4/tests.csv) · [目标与等夹扣数对照](surface_study/data/a4/A4-Targets.png)

## A5 几何与执行验证

在 500 个独立配对种子上，读取同伴早期材料使 Mobile 的平均 TV 在圆柱和双经圈球面上分别降低 3.79 和约 0.635 个百分点。球面适配了坐标与目标轮廓，预测模型权重保持冻结。

![双经圈球面脱模、四臂运动与平面差速轨迹](surface_study/data/a5/A5-Geometry.png)

三维执行仿真中，Fixed 完成 231/240 次，Mobile 完成 228/240 次。Robotarium 本地仿真从指定姿态出发时，侧移让行使完工数从 1/20 增至 20/20。计入模拟器的随机驶入过程后，从 0/20 增至 16/20。没有提交实机任务。

[A5 报告与复现命令](surface_study/A5-Geometry-Validation.md) · [Robotarium 实机脚本与回传分析](examples/README.md#a5-robotarium-实机提交准备) · [跨几何及执行效应图](surface_study/data/a5/A5-Validation.png) · [轨迹审计](surface_study/data/a5/audit.json)

## 反事实预测开发集 · A3

在 250 个留出开发种子上，预测接合（PJ）使固定平台的平均密度误差降低 4.00 个百分点，移动平台降低 0.54 个百分点。移动平台的目标交换代价同时下降 1.21 个百分点，说明成品对指定图案的匹配优势减弱。预测选路（PR）使固定平台的平均密度误差降低 1.25 个百分点，移动平台未观察到明确改善。

![单步干预与全程预测的配对结果](surface_study/data/a3/A3-Prediction.png)

前两幅图越低越好，第三幅图越高越好。A3 使用独立的训练、参数选择和留出验证种子。A4 直接使用这里冻结的模型。详见 [A3 报告](surface_study/A3-Counterfactual-Prediction.md)。

## 材料反馈与接合 · A2

**读取同伴早期铺设的纤维，对两种平台的影响相反。** 12 趟、交叉处按 30% 概率接合时，移动平台的平均密度误差从 21.88% 降至 18.03%，固定平台从 26.62% 上升到 29.40%。在移动平台上移除夹扣后，读取旧材料使误差上升 3.82 个百分点。

A2 使用 500 个开发种子做配对比较。图中负值表示读取旧材料后误差降低。等夹扣数对照仍保留平台间的方向差异。完整结果见 [A2 报告](surface_study/A2-Material-Stigmergy.md)。

![材料累积、接合与单次观测干预的双平台配对效应](surface_study/data/a2/A2-Study-I.png)

## 实验范围

固定臂的可达范围为基座左右各 6 槽，移动平台可沿圆柱连续移动。两者均使用点机器人。目标为 Angular Uniform、Diagonal 和 Checkerboard。

| 评价指标 | 解释 |
| --- | --- |
| Density TV Error ↓ | 在 32 个等体积单元上比较脱模后的材料份额和目标份额，取绝对差之和的一半 |
| Target Swap Penalty ↑ | 将同一种子下的对角图案和棋盘图案目标互换，计算平均误差增量 |

A1 验证了仿真与反应式基线。A2 让机器人在施工时仅依据局部状态行动，同一件成品按三张目标图离线评分，因此交换代价恒为零。A3 加入局部设计需求，比较预测选路和预测接合。点机器人仿真没有加入实体碰撞、逆运动学或夹扣耗时。

## 复现

在仓库根目录创建 Python 3.9+ 环境。完整测试需要支持 C++14 的 `c++` 编译器。

```sh
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
python3 -m unittest discover -s surface_study -t .
python3 -m surface_study.a3 replay 230250 fixed
python3 -m surface_study.a1 replay 202000 fixed C --out rerun/fixed-C.json
```

### A5 补充验证

球面实验可以直接在主环境运行。完整的 COMPAS FAB、PyBullet 和 Robotarium 本地步骤见 [A5 报告](surface_study/A5-Geometry-Validation.md)。

```sh
python3 -m surface_study.a5.run geometry rerun/a5 --workers 6
```

### A4 正式实验

从仓库中的冻结输入即可重跑。首次运行使用新的输出目录。已有逐种子记录时可直接使用 `check` 复核。单种子回放无需先跑整批实验。

```sh
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 -m surface_study.a4 replay 240000 mobile
python3 -m surface_study.a4 run rerun/a4 --workers 8
python3 -m surface_study.a4 check rerun/a4
```

### 图表与 A3

在 Jupyter 中打开 [Figures.ipynb](Figures.ipynb) 并运行全部单元格即可重绘七张图，使用 Matplotlib 默认样式。仓库内的代码、汇总表与场景数据已足够。也可从仓库根目录运行同一 Notebook，刷新 PNG 和内嵌预览。

```sh
python3 -m surface_study.figures --save-notebook
```

完整重跑 A3 时，逐种子数据写入本地 `rerun/a3`。上面的单种子回放直接读取[已冻结的模型](surface_study/data/a3/models.json)。

```sh
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 -m surface_study.a3 run rerun/a3 --workers 5
python3 -m surface_study.a3 check rerun/a3
```

### A2 与 A1

在仓库根目录运行 A2。对照数据见[均值](surface_study/data/a2/means.csv)、[配对差值](surface_study/data/a2/contrasts.csv)及[分期干预](surface_study/data/a2/temporal.csv)。

```sh
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 -m surface_study.a2 run rerun/a2 --workers 5
python3 -m surface_study.a2 check rerun/a2
python3 -m surface_study.a2 figure rerun/a2
```

独立复现 [A1 双平台基线](surface_study/A1-Baseline-Validation.md) 时使用以下命令。

```sh
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 -m surface_study.a1 run rerun/a1 --workers 5
python3 -m surface_study.a1 check rerun/a1
python3 -m surface_study.a1.figure rerun/a1
```

仓库保存[冻结配置](surface_study/a1/protocol.json)、[目标份额](surface_study/data/density/target_examples.json)、回归测试样本、汇总表和主图。完整轨迹、逐种子明细和模拟器日志由本地运行生成。详见[代码与数据说明](CODEBASE.md)。
