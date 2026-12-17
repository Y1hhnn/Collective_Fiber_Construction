# 仿真代码与数据

[项目首页与快速复现](README.md) · [研究与实验索引](surface_study/README.md)

以下模块共用仓库根目录作为 Python 的运行目录。

| 位置 | 用途 |
| --- | --- |
| [surface_study/a1](surface_study/a1/) | 双平台基线、冻结协议、种子配对、重放、审计和绘图 |
| [surface_study/a2](surface_study/a2/) | 材料累积、夹扣重放、分期单步干预与配对统计 |
| [surface_study/a3](surface_study/a3/) | 反事实采样、岭回归、冻结策略、动作回放与闭环验证 |
| [surface_study/a4](surface_study/a4/) | 正式留出实验、等数量接合对照、配对检验与逐种子审计 |
| [surface_study/a5](surface_study/a5/) | 球面校准、跨几何复验、UR5 与曲面轨迹预约、Robotarium 本地执行和轨迹审计 |
| [Figures.ipynb](Figures.ipynb) | 各阶段的图表源代码与已执行输出，使用 Matplotlib 默认样式 |
| [surface_study/geometry.py](surface_study/geometry.py) | 异步铺设、周期坐标、工作域和交叉事件 |
| [surface_study/density_screen.py](surface_study/density_screen.py) | 沿释放后的线段积分，按原始铺设长度计算材料份额 |
| [open_surface/model.py](open_surface/model.py) | 共享接合数据结构和脱模平衡求解 |
| [fiber](fiber/) | 基础参数、随机输入和接合逻辑。旧策略使用 [clip_model.npz](reference/clip_model.npz) |
| [surface_study/data](surface_study/data/) | 冻结输入、实验汇总和主图 |
| [surface_study/fixtures](surface_study/fixtures/) | 从早期实验截取的回归测试数据 |

## 开发约定

逐种子输出写入 `rerun/`。完整数据目录由每次运行创建。各阶段的 `check` 命令需要完整的原始记录。所有图表均可从仓库内的汇总表、场景数据和仿真代码重绘。A1 与 A2 的绘图命令分别执行 [Figures.ipynb](Figures.ipynb) 中对应的代码单元。提交结果时保留协议、输入数据、可复现脚本和有解释的汇总文件。

`fixtures/mobile.csv` 取自趟数扩展实验中种子 175000、Random30 的五个趟数和两种观测条件。`fixtures/geometry.csv.gz` 提取四类几何复核表中的种子、选路、接合、长度和夹扣数，并保留回归测试读取的对角图案误差。两个文件作为冻结参考，不随日常复跑更新。
