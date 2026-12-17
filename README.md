# Collective Fiber Construction

MAE 6870 · Engineering Collective Intelligence · Yihan Zhao

四台机器人在圆柱模具上各铺设一根连续纤维。每台往返铺设 12 趟，每趟 24 步，共 1,152 段。移除模具后，两端固定环和交叉处的夹扣共同约束纤维。研究关注一个问题 **机器人读取同伴先前铺设的材料，能否改善脱模后的三维材料分布？**

[研究设计](surface_study/Project-Design.md) · [A2 材料反馈与接合](surface_study/A2-Material-Stigmergy.md) · [A1 验证报告](surface_study/A1-Baseline-Validation.md) · [实验索引](surface_study/README.md) · [执行示例](examples/README.md)

## 当前结果 · A2

**读取同伴早期铺设的纤维，对两种平台的影响相反。** 12 趟、交叉处按 30% 概率接合时，移动平台的平均密度误差从 21.88% 降至 18.03%，固定平台从 26.62% 上升到 29.40%。在移动平台上移除夹扣后，读取旧材料使误差上升 3.82 个百分点。

A2 使用 500 个开发种子做配对比较。图中负值表示读取旧材料后误差降低。等夹扣数对照仍保留平台间的方向差异。完整结果见 [A2 报告](surface_study/A2-Material-Stigmergy.md)。

![材料累积、接合与单次观测干预的双平台配对效应](surface_study/data/a2/A2-Study-I.png)

## 实验范围

固定臂的可达范围为基座左右各 6 槽，移动平台可沿圆柱连续移动。两者均使用点机器人。目标为 Angular Uniform、Diagonal 和 Checkerboard。

| 评价指标 | 解释 |
| --- | --- |
| Density TV Error ↓ | 在 32 个等体积单元上比较脱模后的材料份额和目标份额，取绝对差之和的一半 |
| Target Swap Penalty ↑ | 将同一种子下的对角图案和棋盘图案目标互换，计算平均误差增量 |

A1 验证了仿真与反应式基线。A2 让机器人在施工时仅依据局部状态行动，同一件成品按三张目标图离线评分，因此交换代价恒为零。A3 将研究预测选路和预测接合。点机器人仿真没有加入实体碰撞、逆运动学或夹扣耗时。

## 复现

在仓库根目录创建 Python 3.9+ 环境。完整测试需要支持 C++14 的 `c++` 编译器。

```sh
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
python3 -m unittest discover -s surface_study -t .
python3 -m surface_study.a1 replay 202000 fixed C --out rerun/fixed-C.json
```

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
