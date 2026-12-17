# Collective Fiber Construction

MAE 6870 · Engineering Collective Intelligence · Yihan Zhao

四台机器人在圆柱模具上各铺设一根连续纤维。每台往返铺设 12 趟，每趟 24 步，共 1,152 段。移除模具后，两端固定环和交叉处的夹扣共同约束纤维。研究关注一个问题 **机器人读取同伴先前铺设的材料，能否改善脱模后的三维材料分布？**

[研究设计](study_v7/surface_study/Project-Design.md) · [A1 验证报告](study_v7/surface_study/A1-Baseline-Validation.md) · [实验索引](study_v7/surface_study/README.md) · [执行示例](examples/README.md)

## 当前结果

A1 已完成 96 个开发种子和 500 个独立配对验证种子的基线测试。固定臂的可达范围为基座左右各 6 槽，移动平台可沿圆柱连续移动。两者均使用点机器人。下图左侧比较读取与遮蔽同伴早期材料时的误差，负值表示读取材料后误差降低。右侧显示各高度带进入内圈的材料比例。

![固定与移动平台上的材料反馈效应和脱模后径向分布](study_v7/surface_study/data/a1/A1-Baselines.png)

| 评价指标 | 解释 |
| --- | --- |
| Density TV Error ↓ | 在 32 个等体积单元上比较脱模后的材料份额和目标份额，取绝对差之和的一半 |
| Target Swap Penalty ↑ | 将同一种子下的对角图案和棋盘图案目标互换，计算平均误差增量 |

主实验的目标为 Angular Uniform、Diagonal 和 Checkerboard。A1 检验仿真与反应式基线。预测选路和预测接合属于后续研究。点机器人仿真没有加入实体碰撞、逆运动学或夹扣耗时。

## 复现

在仓库根目录创建 Python 3.9+ 环境。完整测试需要支持 C++14 的 `c++` 编译器。

```sh
python3 -m venv .venv
source .venv/bin/activate
cd study_v7
python3 -m pip install -r requirements.txt
python3 -m unittest discover -s surface_study -t .
python3 -m surface_study.a1 replay 202000 fixed C --out rerun/fixed-C.json
```

继续在 `study_v7` 运行完整验证。复现结果写入本地 `rerun/a1`，可与[已保存的均值](study_v7/surface_study/data/a1/means.csv)和[配对差值](study_v7/surface_study/data/a1/contrasts.csv)核对。

```sh
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 -m surface_study.a1 run rerun/a1 --workers 5
python3 -m surface_study.a1 check rerun/a1
python3 -m surface_study.a1.figure rerun/a1
```

仓库保存[冻结配置](study_v7/surface_study/a1/protocol.json)、[目标份额](study_v7/surface_study/data/density/target_examples.json)、回归测试样本、汇总表和主图。完整轨迹、逐种子明细和模拟器日志由本地运行生成。详见[代码与数据说明](study_v7/README.md)。
